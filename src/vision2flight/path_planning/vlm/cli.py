"""The only network-enabled operation is an explicit install."""
import argparse
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from .model import DEFAULT, Qwen, install
from .live import LivePlanner, TASK
from ...controller.runs import resolve_policy
from ...controller.flight import load_policy
from .tool import Frame
from ...simulation.courses import course


def rollout(args):
    """Exercise online planning at 50 Hz without opening the pilot window."""
    sim, rings, _ = course(args.course, provider=None)
    model = Qwen(args.model_dir, args.device)
    planner = LivePlanner(load_policy(resolve_policy("ppo")), rings, args.task, model=model)
    try:
        # Keep model startup out of the flight clock.
        model.plan(Frame.capture(sim, sim.rgbd()), rings[0].center, args.task)
        start = perf_counter()
        while planner.tick < args.seconds*50 and not sim.collision and planner.passed < len(rings):
            if planner.pending is not None:
                if planner.pending.done():
                    planner.observe(sim, sim.rgbd())
            elif planner.ready(sim):
                planner.observe(sim, sim.rgbd())
            planner.step(sim, {})
            sleep(max(0., start+planner.tick*.02-perf_counter()))
        print(f"Time {sim.data.time:.1f} s | rings {planner.passed}/{len(rings)} | "
              f"contact {sim.collision} | position {sim.data.qpos[:3].round(2)}")
    finally:
        planner.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["install", "benchmark", "rollout"])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--points", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--course", type=int)
    args = parser.parse_args()
    if args.command == "install":
        print(install(args.model_dir))
        return
    if args.command == "rollout":
        return rollout(args)
    if args.runs < 1:
        parser.error("--runs must be positive")
    sim, rings, _ = course(args.course, provider=None)
    try:
        frame = Frame.capture(sim, sim.rgbd())
    finally:
        sim.close()
    start = perf_counter()
    model = Qwen(args.model_dir, args.device)
    print(f"Local model loaded in {perf_counter()-start:.2f} s")
    times = []
    for i in range(args.runs+1):
        path, code, ms = model.plan(frame, rings[0].center, args.task, args.points)
        print(f"{i:2d}  {ms:6.1f} ms   set_waypoints({code})   {path[1:].round(2).tolist()}")
        if i:
            times.append(ms)
    print(f"Warm RGB-D to tool latency | median {np.median(times):.1f} ms | "
          f"p95 {np.percentile(times, 95):.1f} ms")
