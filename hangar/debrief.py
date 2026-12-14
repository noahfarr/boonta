import re
import shlex
from pathlib import Path

DROPPED_OVERRIDES = (
    "logger",
    "loggers",
    "artifact",
    "artifacts",
    "seed",
    "num_steps",
    "num_epochs",
    "num_processes",
    "checkpoint",
    "metric",
    "curriculum",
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
    arguments = [
        shlex.quote(argument) for argument in [f"checkpoint={run_dir}", *overrides]
    ]
    command = " \\\n    ".join(["boonta evaluate", *arguments])
    print(f"\nEvaluate this run with:\n\n  {command}\n", flush=True)
