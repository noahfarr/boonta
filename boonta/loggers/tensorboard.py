import json
from pathlib import Path

import jax
import numpy as np
from tensorboardX import SummaryWriter

from boonta.artifacts import Metrics, Text, Video
from boonta.utils import PyTree


class TensorboardLogger:
    def __init__(
        self,
        directory: str = ".",
        cfg=None,
        flush_secs: int = 30,
        **kwargs,
    ):
        self.writer = None
        if jax.process_index() != 0:
            return
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(logdir=str(directory), flush_secs=flush_secs)
        if cfg is not None:
            self.writer.add_text(
                "config",
                f"```json\n{json.dumps(cfg, indent=2, default=str)}\n```",
                global_step=0,
            )

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        steps = np.asarray(jax.device_get(steps)).reshape(-1)
        start, end = int(steps.min()), int(steps.max())
        num_steps = end - start
        data = jax.device_get(data)
        for key, value in data.items():
            row = np.asarray(value).reshape(-1)
            length = len(row)
            if length == 0:
                continue
            grid = start + (np.arange(length) + 1) * num_steps // length
            finite = np.isfinite(row)
            for step, scalar in zip(grid[finite].tolist(), row[finite].tolist()):
                self.writer.add_scalar(key, scalar, global_step=step)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        data = jax.device_get(data)
        for key, value in data.items():
            if isinstance(value, str):
                self.writer.add_text(key, value, global_step=0)
                continue
            array = np.asarray(value)
            if array.size != 1:
                continue
            scalar = array.item()
            if np.isfinite(scalar):
                self.writer.add_scalar(key, float(scalar), global_step=0)

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        if isinstance(artifact, Metrics):
            self.log(artifact.data, steps=step)
        elif isinstance(artifact, Text):
            self.writer.add_text(artifact.name, str(artifact.data), global_step=step)
        elif isinstance(artifact, Video):
            frames = np.asarray(artifact.data, dtype=np.uint8)
            if frames.ndim == 3:
                frames = np.repeat(frames[..., None], 3, axis=-1)
            frames = frames[..., :3]
            video = np.transpose(frames, (0, 3, 1, 2))[None]
            self.writer.add_video(
                artifact.name, video, global_step=step, fps=artifact.fps
            )

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
