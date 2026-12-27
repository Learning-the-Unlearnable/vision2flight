"""Common trajectory generation, NumPy inference and MuJoCo evaluation."""
import numpy as np

from ..path_planning.horizon import RollingPlan
from ..simulation.challenge import Blockage
from .baseline import DT, SPEED, Flight as Baseline


def reference(path, speed=SPEED, rolling=False):
    distance = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    t = np.arange(0., distance[-1]/speed+1.6, DT)
    raw = np.column_stack([np.interp(t*speed, distance, axis) for axis in path.T])
    # Round sharp lattice turns with a short symmetric filter.
    kernel = np.exp(-.5*(np.arange(-30, 31)/10)**2)
    padded = np.pad(raw, ((30, 30), (0, 0)), mode="edge")
    if rolling:
        # A revision starts mid-flight. Preserve the starting position and
        # velocity instead of adding a new acceleration ramp on every update.
        padded[:30] = 2*raw[0] - raw[30:0:-1]
    positions = np.column_stack([np.convolve(x, kernel/kernel.sum(), mode="valid")
                                 for x in padded.T])
    return np.column_stack((positions, np.gradient(positions, DT, axis=0)))


def predict(weights, x):
    for w, b in zip(weights[::2], weights[1::2]):
        x = np.tanh(w @ x + b)
    return x


def load_policy(path):
    if str(path).endswith(".npy"):
        return np.load(path)
    with np.load(path) as arrays:
        return [arrays[k] for k in arrays.files]


def disturb(sim, step, gusts):
    if step in gusts:
        sim.data.qvel[:3] += gusts[step]


def impulses(seed, amplitude):
    rng = np.random.default_rng(seed)
    return {i: rng.uniform(-amplitude, amplitude, 3) for i in range(125, 10000, 200)}


class Policy:
    """One actor emits three residual velocities and the hold decision."""
    def __init__(self, weights):
        self.weights = weights
        self.command = np.zeros(3)
        self.turn = 0.
        self.holding = False
        self.integrated = weights[0].shape[1] == 21

    def follow(self, sim, preview, stale, tick, approach=None):
        target, vel = preview[0, :3], preview[0, 3:]
        if tick % 5 == 0:
            obs = np.r_[5*(target-sim.data.qpos[:3]), vel-sim.data.qvel[:3], vel,
                        preview[15, 3:]-vel, self.command-vel, 5*(target-sim.hold)]
            if self.integrated:
                gap = min(sim.range_to(point) for point in preview[10::10, :3])
                # Sweep the near sides too. A crossing object can hit the hull
                # before its front face intersects the path centerline.
                dx, dy = preview[15, :2]-preview[0, :2]
                length = np.hypot(dx, dy)
                if length > .1:
                    side = .36*np.array([-dy, dx, 0.])/length
                    gap = min(gap, sim.range_to(preview[15, :3]+side, changes_only=True),
                              sim.range_to(preview[15, :3]-side, changes_only=True))
                obs = np.r_[obs, np.isfinite(gap), max(0., 1-gap), stale]
            action = predict(self.weights, obs)
            self.holding = self.integrated and action[3] > 0
            limit = max(1., sim.speed + .15)
            self.request = np.clip(preview[6, 3:] + 1.8*(target-sim.hold) + .55*action[:3], -limit, limit)
        if self.holding:
            self.command.fill(0)
            self.turn = 0.
            sim.step()
            return
        request = self.request
        if approach is not None:
            # Reserve braking distance for the upcoming change of direction.
            remaining = np.linalg.norm(approach-sim.data.qpos[:3])
            cruise = np.sqrt(.45**2 + 2*1.1*max(0., remaining-.45))
            request = request*min(1., cruise/max(np.linalg.norm(request), 1e-8))
        self.command += .18*(request-self.command)
        c, s = np.cos(sim.yaw), np.sin(sim.yaw)
        dx, dy = preview[30, :2]-target[:2]
        yaw = np.arctan2(c*dy-s*dx, c*dx+s*dy)
        rate = np.clip(4*yaw, -1.5, 1.5) if np.hypot(dx, dy) > .06 else 0.
        self.turn += np.clip(rate-self.turn, -.09, .09)
        x, y, z = self.command
        sim.step(c*x+s*y, c*y-s*x, z, self.turn)


class Execution:
    """Physics time continues during stops. The path clock advances on follow."""
    def __init__(self, path, weights, rings, obstacle=False, replan=False, speed=SPEED):
        self.speed = speed
        self.approach = None
        self.rings = rings
        self.baseline = isinstance(weights, np.ndarray)
        self.tracker = Baseline(path, weights, rings) if self.baseline else Policy(weights)
        self.tick = self.index = self.passed = self.hold_ticks = 0
        self.holding = self.stale = False
        self.min_gap = np.inf
        self.replace_path(path)
        self.stream = RollingPlan(self.ref) if replan else None
        self.block = Blockage(self.ref) if obstacle else None

    def replace_path(self, path, final=True):
        """Install absolute XYZ waypoints without resetting pose, commands or rings."""
        points = np.asarray(path, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or not np.isfinite(points).all()):
            raise ValueError("Expected at least two finite XYZ points")
        rolling = not final and hasattr(self, "ref") and self.tick > 0
        if hasattr(self, "ref"):
            anchor = self.target[:3]
            if np.linalg.norm(points[0]-anchor) > 1e-6:
                points = np.vstack([anchor, points])
        if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-6):
            raise ValueError("Repeated adjacent waypoints")
        self.ref = reference(points, self.speed, rolling)
        self.index = self.origin = 0
        self.final = final
        if not final:
            self.ref = self.ref[:-79]
        self.stream = None

    @property
    def target(self):
        return self.ref[self.index-self.origin]

    @property
    def finished(self):
        return self.final and self.index-self.origin >= len(self.ref)-31

    def block_ahead(self):
        if self.block and self.tick < self.block.end:
            return
        try:
            self.block = Blockage(self.ref, self.index-self.origin)
        except ValueError:
            return
        delay = self.tick - (self.index-self.origin)
        self.block.start += delay
        self.block.end += delay

    def step(self, sim, gusts):
        if self.finished or sim.collision:
            return
        if self.stream:
            message = self.stream.poll(self.tick, self.index)
            if message:
                self.ref, self.final = message
                self.origin = self.index
        if self.block:
            self.block.update(sim, self.tick)
        disturb(sim, self.tick, gusts)
        pos = sim.data.qpos[:3].copy()
        i = self.index-self.origin
        preview = self.ref[i:i+61]
        self.stale = not self.final and len(preview) <= 6
        if len(preview) < 61:
            preview = np.pad(preview, ((0, 61-len(preview)), (0, 0)), mode="edge")
        if self.baseline:
            self.tracker.follow(sim, preview[0, :3], preview[15, :3])
        else:
            self.tracker.follow(sim, preview, self.stale, self.tick, self.approach)
            self.holding = self.tracker.holding
        self.hold_ticks += int(self.holding)
        # Don't let the path clock outrun the drone during a smooth start.
        forward = self.target[3:]
        lagging = (sim.open_field and (self.target[:3]-sim.hold) @ forward
                   > .35*max(.1, np.linalg.norm(forward)))
        if not self.holding and not lagging and i+1 < len(self.ref):
            self.index += 1
        if self.passed < len(self.rings) and self.rings[self.passed].crossed(pos, sim.data.qpos[:3]):
            self.passed += 1
        if self.block and self.block.start <= self.tick < self.block.end:
            delta = abs(sim.data.qpos[:3]-self.block.point)-sim.model.geom("block").size
            gap = np.linalg.norm(np.maximum(delta, 0))-np.linalg.norm(sim.model.geom("hull").size)
            self.min_gap = min(gap, self.min_gap)
        self.tick += 1


def evaluate(course, weights, gusts, obstacle=False, replan=False):
    sim, rings, path = course
    sim.reset()
    run = Execution(path, weights, rings, obstacle, replan, sim.speed)
    errors, tilt, heading, rates, stopped = [], [], [], [], []
    for _ in range(2*len(run.ref)+250):
        if run.finished or sim.collision:
            break
        run.step(sim, gusts)
        errors.append(np.linalg.norm(sim.data.qpos[:3]-run.target[:3]))
        rates.append(np.linalg.norm(sim.data.qvel[3:5]))
        tilt.append(np.arccos(np.clip(sim.rotation[2, 2], -1, 1)))
        vx, vy = run.target[3:5]
        if np.hypot(vx, vy) > .3 and not run.holding:
            heading.append(np.arccos(np.clip((vx*np.cos(sim.yaw)+vy*np.sin(sim.yaw))
                                             / np.hypot(vx, vy), -1, 1)))
        if run.block and run.block.start+50 <= run.tick < run.block.end:
            stopped.append(np.linalg.norm(sim.data.qvel[:3]))
    return dict(rms_cm=100*np.sqrt(np.mean(np.square(errors))),
                peak_cm=100*max(errors), tilt_deg=np.degrees(np.mean(tilt)),
                roll_pitch_dps=np.degrees(np.mean(rates)), yaw_deg=np.degrees(np.mean(heading or [np.pi])),
                rings=run.passed, collision=int(bool(sim.collision)),
                finished=int(run.finished and run.passed == len(rings) and not sim.collision),
                hold_s=run.hold_ticks*DT, stop_ok=int(bool(stopped) and np.mean(stopped)<.1
                                                      and not sim.collision),
                clearance_cm=100*run.min_gap if np.isfinite(run.min_gap) else 0.,
                replans=run.stream.count-1 if run.stream else 0)
