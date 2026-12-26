"""One pending camera snapshot, one local model and an independent 50 Hz flight loop."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .model import Qwen, DEFAULT
from .tool import Frame
from ...controller.flight import Execution, disturb


TASK = "Pass through the next yellow gate, then proceed to the next gate."


class LivePlanner:
    def __init__(self, weights, rings, task=TASK, directory=DEFAULT, model=None):
        self.weights, self.rings, self.task = weights, rings, task
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen")
        self.loader = self.worker.submit(Qwen, directory) if model is None else None
        self.model = model
        self.pending = None
        self.reset()

    def reset(self):
        if self.pending:
            self.pending.cancel()
        self.pending = None
        self.feedback = ""
        self.scan = 0.
        self.rejections = 0
        self.flight = None
        self.path = None
        self.tick = self.passed = self.next_tick = 0
        self.status = "Loading Qwen" if self.model is None else "Waiting for RGB-D"

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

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
        if self.model is None:
            if not self.loader.done():
                return
            self.model = self.loader.result()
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
            self.flight = Execution(self.path, self.weights, self.rings)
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
