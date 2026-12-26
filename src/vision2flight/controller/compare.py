"""Paired MuJoCo evaluation. Keep unobstructed tracking separate from stop tests."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .flight import evaluate, impulses, load_policy
from .runs import resolve_policy
from ..simulation.courses import course


def scenarios(seed, count, gust=.45):
    return [(course(i), impulses(i, gust)) for i in range(seed, seed+count)]


def benchmark(cases, model):
    clear = [evaluate(c, model, wind, replan=True) for c, wind in cases]
    blocked = [evaluate(c, model, wind, obstacle=True, replan=True) for c, wind in cases]
    stats = {k: float(np.mean([s[k] for s in clear])) for k in clear[0]
             if k not in ("stop_ok", "clearance_cm")}
    for key in ("collision", "finished", "stop_ok", "clearance_cm", "hold_s"):
        stats["blocked_"+key] = float(np.mean([s[key] for s in blocked]))
    stats["worst_clearance_cm"] = min(s["clearance_cm"] for s in blocked)
    return stats


def report(base, result):
    print(f"{'MuJoCo':<24} {'Baseline':>10} {'PPO':>10} {'PPO - base':>12}")
    for title, key, scale in (
        ("Tracking RMS (cm)", "rms_cm", 1),
        ("Roll/pitch (deg/s)", "roll_pitch_dps", 1),
        ("Heading error (deg)", "yaw_deg", 1),
        ("Free route (%)", "finished", 100),
        ("Stopped (%)", "blocked_stop_ok", 100),
        ("Blocked route (%)", "blocked_finished", 100),
        ("Any contact (%)", "blocked_collision", 100),
        ("Min clearance (cm)", "worst_clearance_cm", 1),
    ):
        a, b = base[key]*scale, result[key]*scale
        print(f"{title:<24} {a:10.2f} {b:10.2f} {b-a:+12.2f}")
    print(flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--ppo", default="ppo")
    parser.add_argument("--seed", type=int, default=910000)
    parser.add_argument("--courses", type=int, default=10)
    parser.add_argument("--gust", type=float, default=.45)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.courses < 1:
        parser.error("Use a positive course count")
    models = [resolve_policy(name) for name in (args.baseline, args.ppo)]
    cases = scenarios(args.seed, args.courses, args.gust)
    print(f"Baseline  {models[0]}\nPPO       {models[1]}")
    print(f"{args.courses} courses x 2 scenarios | seed {args.seed} | gust {args.gust} m/s")
    results = [benchmark(cases, load_policy(p)) for p in models]
    report(*results)
    if args.output:
        with args.output.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=["policy", "seed", "courses", "gust", *results[0]], lineterminator="\n")
            writer.writeheader()
            for model, result in zip(models, results):
                writer.writerow(dict(policy=f"{model.parent.parent.name}/{model.parent.name}/{model.name}",
                                     seed=args.seed, courses=args.courses, gust=args.gust, **result))


if __name__ == "__main__":
    main()
