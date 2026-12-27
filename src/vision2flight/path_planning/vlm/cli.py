"""Local VLM service, benchmark, rollout and explicit weight installation."""
import argparse
from time import perf_counter, sleep

import numpy as np

from .model import Qwen, install
from .server import Client, model_options, serve
from .front import FrontFrame
from .live import LivePlanner, RingPlanner, default_task
from ...controller.runs import resolve_policy
from ...controller.flight import load_policy
from .tool import Frame
from ...simulation.courses import course, select_course, map_options


def rollout(args):
    """Exercise online planning at 50 Hz without opening the pilot window."""
    sim, rings, _ = course(args.course, None, args.map)
    model = Client(args.port) if args.backend == "server" else Qwen(args.model_dir, args.device)
    sim.speed = args.speed
    ring_map = sim.open_field
    planner_type = RingPlanner if ring_map else LivePlanner
    planner = planner_type(load_policy(resolve_policy("ppo")), rings, args.task, model=model)
    try:
        # Keep model startup out of the flight clock.
        if not ring_map:
            model.plan(Frame.capture(sim, sim.rgbd()), rings[0].center, args.task)
        start = perf_counter()
        while planner.tick < args.seconds*50 and not sim.collision:
            done = planner.finished if ring_map else planner.passed == len(rings)
            if done:
                break
            ready = planner.pending.done() if planner.pending is not None else planner.ready(sim)
            if ready:
                planner.observe(sim, sim.rgbd())
            planner.step(sim, {})
            sleep(max(0., start+planner.tick*.02-perf_counter()))
        total = len(planner.order) if ring_map else len(rings)
        print(f"Time {sim.data.time:.1f} s | rings {planner.passed}/{total} | "
              f"contact {sim.collision} | position {sim.data.qpos[:3].round(2)}")
    finally:
        planner.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["install", "benchmark", "rollout", "serve"])
    model_options(parser)
    map_options(parser)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--points", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--task")
    parser.add_argument("--course", default="standard", help="standard, random or seed")
    args = parser.parse_args()
    if args.command == "install":
        print(install(args.model_dir))
        return
    if args.command == "serve":
        return serve(args)
    select_course(parser, args)
    print(f"Map {args.map}, course {args.course if args.course is not None else 'standard'}", flush=True)
    args.task = args.task or default_task(args.map)
    if args.command == "rollout":
        return rollout(args)
    if args.runs < 1:
        parser.error("--runs must be positive")
    start = perf_counter()
    model = Client(args.port) if args.backend == "server" else Qwen(args.model_dir, args.device)
    print(f"Model ready in {perf_counter()-start:.2f} s")
    sim, rings, _ = course(args.course, None, args.map)
    try:
        if sim.open_field:
            frame = FrontFrame.capture(sim, sim.rgbd())
            order = model.ring_order(frame, args.task, len(rings))
            print("Qwen order", order)
            # Acquire the target before timing repeated inferences.
            for _ in range(60):
                if order[0] in frame.rims:
                    break
                for _ in range(5):
                    sim.step(yaw_rate=1.35)
                frame = FrontFrame.capture(sim, sim.rgbd())
            else:
                raise SystemExit("First target not found after scanning")
        else:
            frame = Frame.capture(sim, sim.rgbd())
    finally:
        sim.close()
    times = []
    for i in range(args.runs+1):
        if sim.open_field:
            code, ms = model.plan_rings(frame, order[0])
            path = frame.path(code)
        else:
            path, code, ms = model.plan(frame, rings[0].center, args.task, args.points)
        print(f"{i:2d}  {ms:6.1f} ms   set_waypoints({code})   {path[1:].round(2).tolist()}")
        if i:
            times.append(ms)
    print(f"Warm RGB-D to tool latency | median {np.median(times):.1f} ms | "
          f"p95 {np.percentile(times, 95):.1f} ms")
