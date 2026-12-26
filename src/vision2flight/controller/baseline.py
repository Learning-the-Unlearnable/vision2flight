"""Cross-entropy policy search on MuJoCo trajectory returns."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..simulation import Simulation
from ..path_planning import Planner, RINGS
from .runs import create_run

DT = .02
SPEED = .85


class Flight:
    def __init__(self, path, weights, rings=RINGS):
        self.rings = rings
        self.path = path
        self.length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        self.weights = np.asarray(weights).reshape(2, 3)
        self.steps = 0
        self.duration_steps = int((self.length[-1]/SPEED + 1.) / DT)
        self.squared_error = 0.
        self.passed = 0
        self.error = 0.

    def target(self, t):
        distance = min(t * SPEED, self.length[-1])
        i = min(self.length.searchsorted(distance, side="right"), len(self.path)-1)
        fraction = (distance-self.length[i-1]) / (self.length[i]-self.length[i-1])
        return self.path[i-1] + fraction*(self.path[i]-self.path[i-1])

    def follow(self, sim, target, ahead):
        pos = sim.data.qpos[:3]
        features = np.array([target-pos, sim.data.qvel[:3], (ahead-target)/.3])
        # Share horizontal weights across X/Y. Learn vertical control independently.
        action = np.sum(self.weights[[0, 0, 1]].T * features, axis=0)
        c, s = np.cos(sim.yaw), np.sin(sim.yaw)
        x, y, z = action
        direction = ahead - pos
        yaw_error = np.arctan2(direction[1]*c-direction[0]*s, direction[0]*c+direction[1]*s)
        turn = 2*yaw_error if np.linalg.norm(direction[:2]) > .12 else 0.
        sim.step(c*x+s*y, c*y-s*x, z, turn)

    def step(self, sim):
        pos = sim.data.qpos[:3].copy()
        self.follow(sim, self.target(self.steps * DT), self.target(self.steps * DT + .3))
        self.steps += 1
        self.error = np.linalg.norm(sim.data.qpos[:3]-self.target(self.steps * DT))
        self.squared_error += self.error**2
        if self.passed < len(self.rings) and self.rings[self.passed].crossed(pos, sim.data.qpos[:3]):
            self.passed += 1
        return -self.error**2 - .001 * (action @ action)


def rollout(sim, path, weights, offset=0.):
    sim.reset()
    sim.data.qpos[:3] = path[0] + offset
    sim.hold[:] = sim.data.qpos[:3]
    flight = Flight(path, weights)
    total = 0.
    for _ in range(flight.duration_steps):
        total += flight.step(sim)
        if sim.collision:
            return total - 1000, flight
    return total, flight


def train(sim, path, generations, seed):
    rng = np.random.default_rng(seed)
    mean = np.tile([1., 0., .5], 2)
    spread = np.tile([1., .35, .45], 2)
    for generation in range(generations):
        # Common initial conditions within a generation keep returns comparable.
        start = rng.integers(len(path)-6)
        segment = path[start:start+7]
        offset = rng.uniform(-.12, .12, 3)
        population = rng.normal(mean, spread, (12, 6))
        scores = [rollout(sim, segment, w, offset)[0] for w in population]
        elite = population[np.argsort(scores)[-4:]]
        mean = elite.mean(axis=0)
        spread = np.maximum(elite.std(axis=0), .1)
        print(f"Generation {generation+1}: best segment return {max(scores):.3f}", flush=True)
    return mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--run", type=Path,
                        help="Empty output directory (default: models/baseline/experiment-N)")
    output.add_argument("--output", type=Path, help="Explicit .npy file instead of an experiment directory")
    args = parser.parse_args()
    if args.generations < 1:
        parser.error("Use at least one generation")
    try:
        if args.output is None:
            args.run = create_run("baseline", args.run)
            args.output = args.run / "policy.npy"
            (args.run/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
            print(f"Training directory: {args.run.resolve()}", flush=True)
        else:
            if args.output.suffix != ".npy":
                parser.error("--output must be a .npy file")
            if args.output.exists():
                parser.error(f"Output already exists: {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sim = Simulation()
    try:
        path = Planner(sim.model).route(sim.data.qpos[:3])
        weights = train(sim, path, args.generations, args.seed)
        score, flight = rollout(sim, path, weights)
        rms = float(np.sqrt(flight.squared_error/flight.steps))
        print(f"Full route: {flight.passed}/{len(RINGS)} rings, contact={sim.collision}, "
              f"return={score:.2f}, RMS error={rms:.3f} m, final error={flight.error:.3f} m")
        np.save(args.output, weights)
        if args.run is not None:
            metrics = dict(reward=score, rms_cm=100*rms, final_error_cm=100*flight.error,
                           rings=flight.passed, collision=int(sim.collision is not None))
            with (args.run/"metrics.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=metrics)
                writer.writeheader()
                writer.writerow(metrics)
        print(f"Saved policy: {args.output.resolve()}", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
