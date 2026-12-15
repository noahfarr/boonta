import re
import shlex
from pathlib import Path

from hydra.experimental.callback import Callback
from omegaconf import OmegaConf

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


def _evaluation_overrides(overrides) -> list[str]:
    return [
        override
        for override in overrides
        if re.split(r"[./=]", override.lstrip("+~"))[0] not in DROPPED_OVERRIDES
    ]


def _command(program, arguments) -> str:
    return " \\\n    ".join(
        [program, *(shlex.quote(argument) for argument in arguments)]
    )


def debrief(run_dir, overrides) -> None:
    if not (Path(run_dir) / "checkpoints").is_dir():
        return
    command = _command(
        "boonta evaluate",
        [f"checkpoint={run_dir}", *_evaluation_overrides(overrides)],
    )
    print(f"\nEvaluate this run with:\n\n  {command}\n", flush=True)


class Debrief(Callback):
    def on_multirun_end(self, config, **kwargs) -> None:
        if not config.hydra.sweeper._target_.endswith(".BasicSweeper"):
            return
        sweep_dir = Path(config.hydra.sweep.dir).resolve()
        run_dirs = sorted(
            (path for path in sweep_dir.iterdir() if (path / "checkpoints").is_dir()),
            key=lambda path: (len(path.name), path.name),
        )
        groups = {}
        for run_dir in run_dirs:
            overrides = OmegaConf.load(run_dir / ".hydra" / "overrides.yaml")
            groups.setdefault(tuple(_evaluation_overrides(overrides)), []).append(
                str(run_dir)
            )
        for overrides, checkpoints in groups.items():
            command = _command(
                "boonta evaluate -m",
                [f"checkpoint={','.join(checkpoints)}", *overrides],
            )
            print(f"\nEvaluate these runs with:\n\n  {command}\n", flush=True)
