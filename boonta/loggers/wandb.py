import dataclasses
import html
import tempfile

import jax
import numpy as np
import wandb

from boonta.artifacts import Checkpoint, Metrics, Text, Video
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
        **kwargs,
    ):
        self.run = None
        self.checkpoint = None
        if jax.process_index() != 0:
            return
        self.run = wandb.init(
            entity=entity,
            project=project,
            name=name,
            group=group,
            mode=mode,
            dir=directory,
            config=dict(cfg or {}),
            reinit="create_new",
            settings=wandb.Settings(quiet=True, silent=True),
        )

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        steps = np.asarray(jax.device_get(steps)).reshape(-1)
        start, end = int(steps.min()), int(steps.max())
        num_steps = end - start
        data = jax.device_get(data)

        rows: dict[int, dict] = {}
        for k, v in data.items():
            row = np.asarray(v).reshape(-1)
            length = len(row)
            if length == 0:
                continue
            grid = start + (np.arange(length) + 1) * num_steps // length
            finite = np.isfinite(row)
            for step, value in zip(grid[finite].tolist(), row[finite].tolist()):
                rows.setdefault(step, {})[k] = value

        for step in sorted(rows):
            self.run.log(rows[step], step=step)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        data = jax.device_get(data)
        for k, v in data.items():
            value = np.asarray(v)
            if value.size == 1 and np.issubdtype(value.dtype, np.number):
                scalar = float(value.reshape(()).item())
                if np.isfinite(scalar):
                    self.run.summary[k] = scalar
            elif value.ndim == 0:
                self.run.summary[k] = value.item()
            else:
                self.run.summary[k] = v

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        if isinstance(artifact, Checkpoint):
            self.checkpoint = dataclasses.replace(
                artifact, data=jax.device_get(artifact.data)
            )
        elif isinstance(artifact, Metrics):
            self.run.log(dict(artifact.data), step=step)
        elif isinstance(artifact, Text):
            escaped = html.escape(str(artifact.data))
            self.run.log(
                {artifact.name: wandb.Html(f"<pre>{escaped}</pre>")}, step=step
            )
        elif isinstance(artifact, Video):
            with tempfile.TemporaryDirectory() as directory:
                path = artifact.encode(f"{directory}/{artifact.name}.mp4")
                self.run.log({artifact.name: wandb.Video(path)}, step=step)

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.checkpoint is not None:
            from flax import serialization

            model = wandb.Artifact(f"model-{self.run.id}", type="model")
            with model.new_file("model.msgpack", mode="wb") as f:
                f.write(serialization.to_bytes(self.checkpoint.data))
            self.run.log_artifact(model)
        self.run.finish()
