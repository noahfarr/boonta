import re
import shlex
from pathlib import Path

DROPPED_OVERRIDES = (
    "logger",
    "loggers",
    "artisan",
    "artisans",
    "seed",
    "num_steps",
    "num_epochs",
    "num_processes",
    "checkpoint",
    "metric",
    "hydra",
)


def debrief(run_dir, overrides) -> None:
    if not (Path(run_dir) / "checkpoints").is_dir():
        return
    overrides = [
        override
        for override in overrides
        if re.split(r"[./=]", override.lstrip("+~"))[0] not in DROPPED_OVERRIDES
    ]
    command = "boonta evaluate " + shlex.join([f"checkpoint={run_dir}", *overrides])
    print(f"\nevaluate this run with\n\n  {command}\n", flush=True)
