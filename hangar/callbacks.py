import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import jax
from hydra.core.utils import JobStatus
from hydra.experimental.callback import Callback
from omegaconf import OmegaConf

from boonta.utils import resolve_checkpoint

DROPPED_OVERRIDES = (
    "logger",
    "loggers",
    "artifact",
    "artifacts",
    "seed",
    "num_steps",
    "num_artifacts",
    "num_processes",
    "checkpoint",
    "metric",
    "curriculum",
    "hydra",
)


class PrintEvaluateCommandCallback(Callback):
    def on_job_end(self, config, job_return, **kwargs) -> None:
        if job_return.status == JobStatus.COMPLETED and jax.process_index() == 0:
            self.print_command(
                "this run", "boonta evaluate", [Path(config.hydra.runtime.output_dir)]
            )

    def on_multirun_end(self, config, **kwargs) -> None:
        if config.hydra.sweeper._target_.endswith(".BasicSweeper"):
            run_dirs = sorted(
                Path(config.hydra.sweep.dir).resolve().iterdir(),
                key=lambda path: (len(path.name), path.name),
            )
            self.print_command("this multirun", "boonta evaluate -m", run_dirs)

    def print_command(self, what, program, run_dirs) -> None:
        groups = {}
        for run_dir in run_dirs:
            if (run_dir / "checkpoints").is_dir():
                overrides = [
                    override
                    for override in OmegaConf.load(run_dir / ".hydra/overrides.yaml")
                    if re.split(r"[./=@]", override.lstrip("+~"))[0]
                    not in DROPPED_OVERRIDES
                ]
                groups.setdefault(tuple(overrides), []).append(str(run_dir))
        for overrides, run_dirs in groups.items():
            latest = [resolve_checkpoint(run_dir) for run_dir in run_dirs]
            commands = {f"Evaluate {what} with:": run_dirs}
            if latest != run_dirs:
                plural = "s" if len(latest) > 1 else ""
                commands[f"Evaluate the latest checkpoint{plural} of {what} with:"] = (
                    latest
                )
            for heading, checkpoints in commands.items():
                arguments = [f"checkpoint={','.join(checkpoints)}", *overrides]
                command = " \\\n    ".join([program, *map(shlex.quote, arguments)])
                print(f"\n{heading}\n\n  {command}\n", flush=True)


class OpenVideoCallback(Callback):
    def on_run_end(self, config, job_return, **kwargs) -> None:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        videos = sorted(
            Path(config.hydra.runtime.output_dir).glob("*.mp4"),
            key=lambda path: path.stat().st_mtime,
        )
        if (
            job_return.status == JobStatus.COMPLETED
            and jax.process_index() == 0
            and videos
            and shutil.which(opener)
            and (
                sys.platform == "darwin"
                or os.environ.get("DISPLAY")
                or os.environ.get("WAYLAND_DISPLAY")
            )
        ):
            subprocess.Popen(
                [opener, videos[-1]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
