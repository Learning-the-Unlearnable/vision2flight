"""Train on randomized references and select checkpoints in full MuJoCo."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .flight import reference, load_policy
from .compare import benchmark, report, scenarios
from .ppo import PPO
from .runs import create_run, resolve_policy
from ..simulation.courses import course


def tracks(seed, count, device):
    refs, starts = [], []
    offset = 0
    for i in range(count):
        sim, _, path = course(seed+i)
        ref = reference(path)
        refs.append(ref)
        starts.append(np.arange(offset, offset+len(ref)-251))
        offset += len(ref)
        sim.close()
    return (torch.tensor(np.vstack(refs), device=device, dtype=torch.float32),
            torch.tensor(np.concatenate(starts), device=device))


def save(file, weights):
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, *weights)
    tmp.replace(file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=480)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--courses", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", type=Path,
                        help="Empty output directory (default: models/ppo/experiment-N)")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--baseline", default="baseline")
    args = parser.parse_args()
    if min(args.updates, args.envs, args.interval, args.courses, args.checkpoint_every, args.epochs) < 1:
        parser.error("Training sizes must be positive")
    try:
        args.baseline = resolve_policy(args.baseline)
        baseline = load_policy(args.baseline)
        if not isinstance(baseline, np.ndarray) or baseline.size != 6:
            raise ValueError("Expected a six-weight baseline checkpoint")
        run = create_run("ppo", args.run)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.run = run
    print(f"Training directory: {run.resolve()}", flush=True)
    config = vars(args).copy()
    for key in ("run", "baseline"):
        path = config[key]
        if path.is_relative_to(Path.cwd()):
            config[key] = path.relative_to(Path.cwd())
    (run/"config.json").write_text(json.dumps(config, default=str, indent=2))
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    agent = PPO(args.device, args.envs, args.epochs)
    print(f"PPO | {args.device} | {args.envs:,} environments | {args.updates} updates "
          f"x {args.epochs} epochs | {args.updates*48*args.envs:,} samples", flush=True)
    print(f"Baseline | {args.baseline}", flush=True)
    cases = scenarios(900000, 2)
    base = benchmark(cases, baseline)
    (run/"baseline.json").write_text(json.dumps(base, indent=2))
    best = None
    reward = 0.
    for step in range(args.updates+1):
        if step:
            if (step-1) % 20 == 0:
                seed = args.seed + ((step-1)//20)*args.courses
                batch = tracks(seed, args.courses, args.device)
            reward = agent.update(batch, .20-.12*step/args.updates)
            if step % 20 == 0:
                print(f"[{step:4d}/{args.updates}]  {step*48*args.envs:>11,} samples  "
                      f"reward {reward:+.4f}", flush=True)
        validate = step % args.interval == 0 or step == args.updates
        if not validate and step % args.checkpoint_every:
            continue
        weights = agent.weights()
        save(run/f"step-{step}.npz", weights)
        save(run/"latest.npz", weights)
        if not validate:
            continue
        row = dict(update=step, samples=step*48*args.envs, reward=reward)
        row.update(benchmark(cases, weights))
        # Never trade a collision or an incomplete course for a lower RMS.
        score = (row["collision"]+row["blocked_collision"],
                 2-row["finished"]-row["blocked_finished"], 1-row["blocked_stop_ok"],
                 row["rms_cm"] + .2*row["peak_cm"] + .6*row["tilt_deg"]
                 + .08*row["roll_pitch_dps"] + .1*row["yaw_deg"])
        improved = best is None or score < best
        if improved:
            best = score
            save(run/"best.npz", weights)
            (run/"best.json").write_text(json.dumps(row, indent=2))
        with (run/"metrics.csv").open("a", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
            if not step:
                writer.writeheader()
            writer.writerow(row)
        print(f"Validation {step} | {'new best' if improved else 'unchanged'}")
        report(base, row)
    print(f"Saved best actor in {run/'best.npz'}")


if __name__ == "__main__":
    main()
