import time
from collections import defaultdict
from pathlib import Path

import jax
import numpy as np

from boonta.artifacts import Metrics, Video
from boonta.utils import PyTree


class FileLogger:
    def __init__(
        self,
        directory: str = ".",
        filename: str = "metrics.npz",
        save_interval: float = 10.0,
        **kwargs,
    ):
        self.directory = Path(directory)
        self.filename = filename
        self.save_interval = save_interval
        self.saved = float("-inf")
        self.history = defaultdict(list)
        self.steps = []

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        step = int(np.asarray(steps).max())
        if not self.steps or self.steps[-1] != step:
            self.steps.append(step)
        index = len(self.steps) - 1
        for key, value in data.items():
            array = np.asarray(value)
            mean = np.nanmean(array) if np.isfinite(array).any() else np.float64(np.nan)
            self.history[key].append((index, mean))
        if time.monotonic() >= self.saved + self.save_interval:
            self.save()

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if isinstance(artifact, Metrics):
            self.log(artifact.data, steps=step)
        elif jax.process_index() == 0 and isinstance(artifact, Video):
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{artifact.name}-{step}.mp4"
            artifact.encode(path)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        pass

    def align(self, entries):
        _, first = entries[0]
        series = np.full((len(self.steps), *first.shape), np.nan)
        for index, value in entries:
            series[index] = value
        return series

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays = {key: self.align(entries) for key, entries in self.history.items()}
        path = self.directory / self.filename
        temporary = path.with_suffix(".npz.tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, steps=np.asarray(self.steps), **arrays)
        temporary.replace(path)
        self.saved = time.monotonic()

    def finish(self) -> None:
        if jax.process_index() == 0 and self.steps:
            self.save()
