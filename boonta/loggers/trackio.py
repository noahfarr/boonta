import dataclasses
import re
import tempfile

import jax
import numpy as np
import trackio

from boonta.artifacts import Checkpoint, Metrics, Text, Video
from boonta.utils import PyTree


class TrackioLogger:
    def __init__(
        self,
        project: str = "boonta",
        name: str | None = None,
        group: str | None = None,
        space_id: str | None = None,
        bucket_id: str | None = None,
        server_url: str | None = None,
        private: bool | None = None,
        resume: str = "never",
        embed: bool = False,
        auto_log_gpu: bool | None = None,
        auto_log_cpu: bool | None = None,
        capture_console: bool | None = None,
        cfg: dict | None = None,
        **kwargs,
    ):
        self.run = None
        self.checkpoint = None
        self.step = 0
        self._logged = False
        if jax.process_index() != 0:
            return
        config = {
            k: v for k, v in (cfg or {}).items() if not str(k).startswith("_")
        }
        options = {
            key: value
            for key, value in (
                ("space_id", space_id),
                ("bucket_id", bucket_id),
                ("server_url", server_url),
                ("private", private),
                ("auto_log_gpu", auto_log_gpu),
                ("auto_log_cpu", auto_log_cpu),
                ("capture_console", capture_console),
            )
            if value is not None
        }
        self.run = trackio.init(
            project=project,
            name=name,
            group=group,
            config=config,
            resume=resume,
            embed=embed,
            **options,
        )

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        steps = np.asarray(jax.device_get(steps)).reshape(-1)
        start, end = int(steps.min()), int(steps.max())
        num_steps = end - start
        self.step = end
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
            self._logged = True

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        data = jax.device_get(data)
        metrics = {}
        for k, v in data.items():
            key = str(k)
            if key.startswith("_"):
                continue
            array = np.asarray(v)
            if array.size == 1 and np.issubdtype(array.dtype, np.number):
                scalar = float(array.reshape(()).item())
                if not np.isfinite(scalar):
                    continue
                value = scalar
            elif array.ndim == 0:
                value = array.item()
            else:
                value = v
            if not self._logged and isinstance(getattr(self.run, "config", None), dict):
                self.run.config[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[key] = value
        if metrics:
            self.run.log(metrics, step=self.step)
            self._logged = True

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        if isinstance(artifact, Checkpoint):
            self.checkpoint = dataclasses.replace(
                artifact, data=jax.device_get(artifact.data)
            )
        elif isinstance(artifact, Metrics):
            self.run.log(dict(artifact.data), step=step)
            self._logged = True
        elif isinstance(artifact, Text):
            text = str(artifact.data)
            fence = "`" * max(
                3, max((len(match) for match in re.findall(r"`+", text)), default=0) + 1
            )
            self.run.log(
                {artifact.name: trackio.Markdown(f"{fence}\n{text}\n{fence}")},
                step=step,
            )
            self._logged = True
        elif isinstance(artifact, Video):
            with tempfile.TemporaryDirectory() as directory:
                path = artifact.encode(f"{directory}/{artifact.name}.mp4")
                self.run.log({artifact.name: trackio.Video(path)}, step=step)
                self._logged = True

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.checkpoint is not None:
            from flax import serialization

            metadata = (
                {"score": float(self.checkpoint.score)}
                if np.isfinite(self.checkpoint.score)
                else None
            )
            with tempfile.TemporaryDirectory() as directory:
                path = f"{directory}/model.msgpack"
                with open(path, "wb") as handle:
                    handle.write(serialization.to_bytes(self.checkpoint.data))
                model = trackio.Artifact(
                    name=f"{self.checkpoint.name}-{self.run.name}",
                    type="model",
                    metadata=metadata,
                )
                model.add_file(path)
                self.run.log_artifact(model, aliases=["latest"])
        current = getattr(getattr(trackio, "context_vars", None), "current_run", None)
        if current is not None and current.get() is self.run:
            trackio.finish()
        else:
            self.run.finish()
