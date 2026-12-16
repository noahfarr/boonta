import json
from pathlib import Path

import jax
import numpy as np

from boonta.artifacts import Metrics, Video
from boonta.utils import PyTree


class FileLogger:
    def __init__(self, directory: str = ".", filename: str = "metrics.jsonl", **kwargs):
        self.directory = Path(directory)
        self.path = self.directory / filename
        self.file = None

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        row = {"step": int(np.asarray(steps).max())}
        for key, value in data.items():
            array = np.asarray(value)
            row[key] = float(np.nanmean(array)) if np.isfinite(array).any() else None
        if self.file is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.file = open(self.path, "a")
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if isinstance(artifact, Metrics):
            self.log(artifact.data, steps=step)
        elif jax.process_index() == 0 and isinstance(artifact, Video):
            self.directory.mkdir(parents=True, exist_ok=True)
            artifact.encode(self.directory / f"{artifact.name}-{step}.mp4")

    def log_summary(self, data: PyTree, **kwargs) -> None:
        pass

    def finish(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
