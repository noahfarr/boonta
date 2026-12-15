import re
import shlex
from pathlib import Path

import jax
from hydra.core.utils import JobStatus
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


class Debrief(Callback):
    def on_job_end(self, config, job_return, **kwargs) -> None:
        run_dir = config.hydra.runtime.output_dir
        if (
            job_return.status != JobStatus.COMPLETED
            or jax.process_index() != 0
            or not (Path(run_dir) / "checkpoints").is_dir()
        ):
            return
        command = _command(
            "boonta evaluate",
            [
                f"checkpoint={run_dir}",
                *_evaluation_overrides(config.hydra.overrides.task),
            ],
        )
        print(f"\nEvaluate this run with:\n\n  {command}\n", flush=True)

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
            print(f"\nEvaluate this multirun with:\n\n  {command}\n", flush=True)
