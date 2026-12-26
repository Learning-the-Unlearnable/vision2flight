"""Allocate training directories without replacing previous experiments."""
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"


def create_run(controller, requested=None):
    if requested is not None:
        run = Path(requested)
        run.mkdir(parents=True, exist_ok=True)
        if any(run.iterdir()):
            raise ValueError(f"Training directory is not empty: {run}")
        return run

    root = MODELS / controller
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name.removeprefix("experiment-")) for path in root.iterdir()
               if path.name.startswith("experiment-")
               and path.name.removeprefix("experiment-").isascii()
               and path.name.removeprefix("experiment-").isdecimal()]
    number = max(numbers, default=0) + 1
    while True:
        run = root / f"experiment-{number}"
        try:
            run.mkdir()
        except FileExistsError:
            number += 1
        else:
            return run


def resolve_policy(name):
    """Allow explicit files or the newest completed baseline/ppo checkpoint."""
    if str(name) not in ("baseline", "ppo"):
        return Path(name)
    root = MODELS / name
    filename = "policy.npy" if name == "baseline" else "best.npz"
    candidates = [p for p in root.glob(f"experiment-*/{filename}")
                  if p.parent.name.split("-")[-1].isdigit()]
    if not candidates:
        raise ValueError(f"No {name} checkpoint under {root}")
    return max(candidates, key=lambda p: int(p.parent.name.split("-")[-1]))
