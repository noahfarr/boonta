import json
import tempfile
from pathlib import Path

import jax
import numpy as np
import wandb

from boonta.artisans import Checkpoint, Metrics, Text, Video
from boonta.utils import PyTree


class WandbLogger:
    def __init__(
        self,
        entity=None,
        project=None,
        name=None,
        group=None,
        mode="disabled",
        directory=".",
        cfg=None,
        seed=0,
        num_seeds=1,
        checkpoint_interval=None,
        run_id=None,
        **kwargs,
    ):
        if jax.process_index() != 0:
            return
        if checkpoint_interval is not None and checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")
        cfg = cfg or {}
        self.cfg = cfg
        self.checkpoint_directory = Path(directory) / "checkpoint-staging"
        self.runs = {
            i: wandb.init(
                entity=entity,
                project=project,
                name=name,
                group=group,
                id=f"{run_id}-{i}" if run_id and num_seeds > 1 else run_id,
                resume="allow" if run_id else None,
                mode=mode,
                dir=directory,
                config={
                    **cfg,
                    "seed": seed + i,
                },
                reinit="create_new",
                settings=wandb.Settings(quiet=True, silent=True),
            )
            for i in range(num_seeds)
        }
        self.checkpoint = None
        self.checkpoint_step = None
        self.uploaded_step = None
        self.checkpoint_interval = checkpoint_interval

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        steps = np.asarray(jax.device_get(steps)).reshape(-1)
        start, end = int(steps.min()), int(steps.max())
        span = end - start
        data = jax.device_get(data)

        rows: list[dict[int, dict]] = [{} for _ in self.runs]
        for k, v in data.items():
            for seed, row in enumerate(v):
                row = np.asarray(row)
                length = len(row)
                if length == 0:
                    continue
                grid = start + (np.arange(length) + 1) * span // length
                finite = np.isfinite(row)
                for step, value in zip(grid[finite].tolist(), row[finite].tolist()):
                    rows[seed].setdefault(step, {})[k] = value

        for seed, run in self.runs.items():
            for step in sorted(rows[seed]):
                run.log(rows[seed][step], step=step)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        data = jax.device_get(data)
        for seed, run in self.runs.items():
            for k, v in data.items():
                value = np.asarray(v)[seed]
                if np.isfinite(value):
                    run.summary[k] = float(value)

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        if isinstance(artifact, Checkpoint):
            self.checkpoint = artifact
            self.checkpoint_step = step
            if self.checkpoint_interval is not None and (
                self.uploaded_step is None
                or step // self.checkpoint_interval
                > self.uploaded_step // self.checkpoint_interval
            ):
                self.save_checkpoint()
        elif isinstance(artifact, Metrics):
            for run in self.runs.values():
                run.log(dict(artifact.data), step=step)
        elif isinstance(artifact, Text):
            html = wandb.Html(f"<pre>{artifact.data}</pre>")
            for run in self.runs.values():
                run.log({artifact.name: html}, step=step)
        elif isinstance(artifact, Video):
            import tempfile

            with tempfile.TemporaryDirectory() as directory:
                path = artifact.encode(f"{directory}/{artifact.name}.gif")
                for run in self.runs.values():
                    run.log({artifact.name: wandb.Video(path)}, step=step)

    def save_checkpoint(self) -> None:
        from flax import serialization

        data = jax.device_get(self.checkpoint.data)
        for run in self.runs.values():
            model = wandb.Artifact(
                f"model-{run.id}",
                type="model",
                metadata={"step": self.checkpoint_step},
            )
            self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.checkpoint_directory) as directory:
                directory = Path(directory)
                (directory / "model.msgpack").write_bytes(serialization.to_bytes(data))
                (directory / "config.json").write_text(
                    json.dumps({**self.cfg, "seed": run.config["seed"]})
                )
                for name in ("model.msgpack", "config.json"):
                    model.add_file(
                        str(directory / name), name=name, policy="immutable", skip_cache=True
                    )
                uploaded = run.log_artifact(
                    model, aliases=["latest", f"step-{self.checkpoint_step}"]
                )
                uploaded.wait()
        self.uploaded_step = self.checkpoint_step

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.checkpoint is not None and self.uploaded_step != self.checkpoint_step:
            self.save_checkpoint()
        for run in self.runs.values():
            run.finish()
