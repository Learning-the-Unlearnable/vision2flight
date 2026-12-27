"""One pending camera snapshot, one local model and an independent 50 Hz flight loop."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .model import Qwen, DEFAULT
from .tool import Frame
from .front import FrontFrame
from ...controller.flight import Execution, disturb


TASK = "Pass through the next yellow gate, then proceed to the next gate."


class AsyncPlanner:
    def __init__(self, weights, rings, task=TASK, directory=DEFAULT, model=None, device="cuda"):
        self.weights, self.rings, self.task = weights, rings, task
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen")
        self.loader = self.worker.submit(Qwen, directory, device) if model is None else None
        self.model = model
        self.pending = None
        self.reset()

    def reset(self):
        if self.pending:
            self.pending.cancel()
        self.pending = None
        self.flight = None
        self.path = None
        self.tick = self.passed = self.next_tick = 0
        self.status = "Loading Qwen" if self.model is None else "Waiting for RGB-D"

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def loaded(self):
        if self.model is None and self.loader.done():
            self.model = self.loader.result()
        return self.model is not None


class LivePlanner(AsyncPlanner):
    def reset(self):
        super().reset()
        self.feedback = ""
        self.scan = 0.
        self.rejections = 0

    def goal(self, sim):
        ring = self.rings[self.passed]
        center = np.array(ring.center)
        normal = np.array(ring.normal)
        # Recover an approach from the wrong side of a directional ring.
        if (sim.data.qpos[:3]-center) @ normal >= 0:
            return center - .85*normal
        return center

    def yaw_error(self, sim):
        dx, dy, _ = self.goal(sim)-sim.data.qpos[:3]
        angle = np.arctan2(dy, dx)-sim.yaw+self.scan
        return np.arctan2(np.sin(angle), np.cos(angle))

    def observe(self, sim, rgbd):
        if sim.collision or self.passed == len(self.rings):
            return
        if not self.loaded():
            return
        if self.pending:
            if not self.pending.done():
                return
            path, code, ms = self.pending.result()
            self.pending = None
            self.status = f"{code}  {ms:.0f} ms"
            moved = np.linalg.norm(sim.data.qpos[:3]-self.frame.origin)
            if self.capture_ring != self.passed or moved >= .65:
                self.status += "  stale"
            elif len(path) <= 1 or not self.accept(sim, path):
                self.status += "  rejected"
                self.rejections += 1
                # Look to either side if repeated depth checks fail. Only a
                # valid subsequent model call may start translational motion.
                if self.rejections >= 2:
                    self.scan = (1., -1., 1.65, -1.65, 0.)[(self.rejections-2) % 5]
                self.feedback = f" Previous {code} failed clearance. Use a different clear marker."
            else:
                self.feedback = ""
                self.scan = self.rejections = 0
            print(f"Qwen  {self.status}", flush=True)
        if self.ready(sim):
            self.frame = Frame.capture(sim, rgbd)
            self.capture_ring = self.passed
            self.pending = self.worker.submit(self.model.plan, self.frame, self.goal(sim), self.task+self.feedback)
            self.next_tick = self.tick+35

    def ready(self, sim):
        tolerance = .2 if self.scan else .72
        return self.tick >= self.next_tick and abs(self.yaw_error(sim)) < tolerance

    def accept(self, sim, path):
        anchor = self.flight.target[:3] if self.flight else sim.data.qpos[:3]
        fresh = [anchor.copy()]
        for point in path[1:]:
            if np.linalg.norm(point-fresh[-1]) < .14:
                continue
            if (point-anchor) @ (point-self.frame.origin) <= 0:
                continue
            if not self.frame.accepts(fresh[-1], point):
                break
            fresh.append(point)
        if len(fresh) < 2:
            return False
        self.path = np.array(fresh)
        if self.flight is None:
            self.flight = Execution(self.path, self.weights, self.rings, speed=sim.speed)
            self.flight.passed = self.passed
        self.flight.replace_path(self.path, final=False)
        self.status += f"  {len(fresh)-1} WP"
        return True

    def step(self, sim, gusts):
        if sim.collision or self.passed == len(self.rings):
            return
        disturb(sim, self.tick, gusts)
        self.tick += 1
        if self.flight and self.flight.stale and (self.scan or abs(self.yaw_error(sim)) >= .72):
            self.path = self.flight = None
        if self.flight is None:
            sim.step(yaw_rate=np.clip(2*self.yaw_error(sim), -1.3, 1.3))
            return
        self.flight.step(sim, {})
        if self.flight.passed > self.passed:
            self.passed = self.flight.passed
            self.feedback = ""
            self.scan = self.rejections = 0
            self.path = self.flight = None
            self.next_tick = self.tick


RING_TASK = "Fly through red, then blue, then green."


def default_task(map_name):
    if map_name == "slalom":
        return "Fly through all 5 rings in this exact order: red, blue, green, yellow, purple."
    return RING_TASK if map_name == "rings" else TASK


class RingSearch:
    """First face the last RGB-D estimate, then scan at different heights."""

    def __init__(self, sim, estimate):
        self.start = sim.data.time
        self.estimate = estimate
        self.base = estimate[2] if estimate is not None else sim.data.qpos[2]
        # At high altitude search down first. The last pass covers the
        # far side of the course's vertical range.
        self.heights = (3., 5.2, 1.2) if self.base >= 3. else (3., 1.2, 5.2)
        self.sign = 1.
        if estimate is not None:
            dx, dy, _ = estimate-sim.data.qpos[:3]
            if dy*np.cos(sim.yaw)-dx*np.sin(sim.yaw) < 0:
                self.sign = -1.
        self.align = min(7., 2.8+abs(self.base-sim.data.qpos[2])) if estimate is not None else 0.

    def step(self, sim):
        elapsed = sim.data.time-self.start
        z = sim.data.qpos[2]
        if elapsed < self.align:
            dx, dy, _ = self.estimate-sim.data.qpos[:3]
            angle = np.arctan2(dy, dx)-sim.yaw
            yaw = np.clip(2*np.arctan2(np.sin(angle), np.cos(angle)), -1.15, 1.15)
            height = np.clip(self.base, .85, 6.)
            phase = "Last sighting"
        else:
            # One full turn per level, with the transition early in the turn.
            sweep = int((elapsed-self.align)/6.5)
            if sweep >= len(self.heights):
                sim.step()
                return "Hovering, target lost"
            height = self.heights[sweep]
            yaw = self.sign*1.1
            phase = f"Scan {sweep+1}/3"
        climb = np.clip(1.3*(height-z), -.65, .65)
        ranges = sim.ranges()
        gap = ranges["up" if climb > 0 else "down"]
        if 0 <= gap < .75:
            climb = 0.
        sim.step(up=climb, yaw_rate=yaw)
        return phase


class RingPlanner(AsyncPlanner):
    """Use world rings only to score crossings of the model's chosen sequence."""

    def reset(self):
        super().reset()
        self.order = ()
        self.revisions = 0
        self.search = None
        self.seen = {}
        self.settled = False

    @property
    def finished(self):
        return self.settled

    @property
    def cleared(self):
        return bool(self.order) and self.passed == len(self.order)

    def ready(self, sim):
        return self.tick >= self.next_tick and not self.cleared and not sim.collision

    def observe(self, sim, rgbd):
        if not self.ready(sim) or not self.loaded():
            return
        if self.pending:
            if not self.pending.done():
                return
            result = self.pending.result()
            self.pending = None
            if not self.order:
                self.order = result
                print("Qwen order", self.order, flush=True)
            elif self.capture_ring == self.passed:
                points, ms = result
                self.status = f"{ms:.0f} ms"
                try:
                    self.install(sim, self.frame.path(points))
                except ValueError as exc:
                    self.status += f"  {exc}"
                print("Qwen", points, self.status, flush=True)
                # Take a fresh observation after motion starts on the first leg.
                self.next_tick = self.tick + 2
                return
        self.frame = FrontFrame.capture(sim, rgbd)
        for name, (u, v, z) in self.frame.rims.items():
            measurement = self.frame.eye + z*self.frame.ray((u, v))
            # Static hoops can be fitted poorly as the rim leaves the frame.
            previous = self.seen.get(name)
            if previous is None:
                self.seen[name] = measurement
            elif np.linalg.norm(previous-measurement) < .8:
                self.seen[name] = .7*previous + .3*measurement
        self.capture_ring = self.passed
        if not self.order:
            self.status = "Reading task"
            self.pending = self.worker.submit(self.model.ring_order, self.frame, self.task, len(self.rings))
        else:
            color = self.order[self.passed]
            if color not in self.frame.rims:
                if self.flight is None or self.flight.stale:
                    self.flight = self.path = None
                    if self.search is None:
                        self.search = RingSearch(sim, self.seen.get(color))
                self.next_tick = self.tick+3
                return
            self.search = None
            if self.flight is None:
                self.status = f"Planning {color}"
            self.pending = self.worker.submit(self.model.plan_rings, self.frame,
                                              self.order[self.passed])

    def install(self, sim, path):
        anchor = self.flight.target[:3] if self.flight else sim.data.qpos[:3]
        fresh = [anchor.copy()]
        for point in path[1:]:
            # Skip points passed while inference was running.
            if (point-anchor) @ (point-self.frame.origin) <= 0:
                continue
            if np.linalg.norm(point-fresh[-1]) >= .1:
                fresh.append(point)
        if len(fresh) < 2:
            raise ValueError("Expired plan")
        self.path = np.array(fresh)
        if self.flight is None:
            self.flight = Execution(self.path, self.weights, (), speed=sim.speed)
        self.flight.replace_path(self.path, final=False)
        self.flight.approach = self.seen[self.order[self.passed]]
        self.revisions += 1
        self.status += f"  plan {self.revisions}  {len(fresh)-1} WP"

    def step(self, sim, gusts):
        from ...simulation.rings import COLORS
        if self.finished or sim.collision:
            return
        disturb(sim, self.tick, gusts)
        self.tick += 1
        if self.cleared:
            sim.step()
            self.settled = np.linalg.norm(sim.data.qvel[:3]) < .05 and abs(sim.data.qvel[5]) < .05
            self.status = "Complete" if self.settled else "Braking"
            return
        if self.flight is None:
            if self.search is None:
                sim.step()
            else:
                self.status = f"{self.search.step(sim)} / {self.order[self.passed]}"
            return
        before = sim.data.qpos[:3].copy()
        self.flight.step(sim, {})
        ring = self.rings[list(COLORS).index(self.order[self.passed])]
        after = sim.data.qpos[:3]
        if ring.crossed(before, after):
            self.passed += 1
            self.path = self.flight = None
            self.next_tick = self.tick
            self.status = "Braking" if self.cleared else "Next ring"
