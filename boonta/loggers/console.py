import time

import jax
import numpy as np
from rich.console import Console
from rich.text import Text

from boonta.artifacts import Metrics
from boonta.utils import PyTree

from .dashboard import SPS, THEME, abbreviate, number


class ConsoleLogger:
    def __init__(
        self,
        total_timesteps=0,
        interval=10.0,
        keys=("training/episode_return", "training/episode_length"),
        **kwargs,
    ):
        self.keys = keys
        self.console = Console(theme=THEME, highlight=False, soft_wrap=True)
        self.total_timesteps = total_timesteps
        self.interval = interval
        self.printed = -float("inf")
        self.step = 0
        self.metrics = {}
        self.pending = False
        self.widths = {}

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        step = int(np.asarray(steps).max())
        metrics = {
            key: float(np.nanmean(array))
            if np.isfinite(array := np.asarray(value)).any()
            else float("nan")
            for key, value in data.items()
        }
        self.metrics = {**self.metrics, **metrics} if step == self.step else metrics
        self.step = step
        self.pending = step > 0
        if self.pending and time.monotonic() - self.printed >= self.interval:
            self.print()

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if isinstance(artifact, Metrics):
            self.log(artifact.data, steps=step)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        pass

    def finish(self) -> None:
        if self.pending:
            self.print()

    def line(self) -> Text:
        step = abbreviate(self.step)
        if self.total_timesteps:
            scale, suffix = next(
                (scale, suffix)
                for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))
                + ((1, ""),)
                if self.total_timesteps >= scale
            )
            total = f"{self.total_timesteps / scale:.2f}{suffix}"
            step = f"{self.step / scale:.2f}{suffix}/{total}"
            self.widths.setdefault("Step", 2 * len(total) + 1)
        fields = [("Step", step, "boonta.name")]
        if SPS in self.metrics:
            fields.append(("SPS", abbreviate(self.metrics[SPS]), "boonta.value.0"))
        for index, key in enumerate(self.keys, start=1):
            if key in self.metrics:
                *_, name = key.split("/")
                fields.append(
                    (
                        name.replace("_", " ").title(),
                        number(self.metrics[key]),
                        f"boonta.value.{index}",
                    )
                )
        text = Text()
        for index, (key, value, style) in enumerate(fields):
            width = self.widths[key] = max(self.widths.get(key, 0), len(value))
            text.append("  " if index else "")
            text.append(f"{key}: ", style="boonta.label")
            text.append(value, style=style)
            text.append(" " * (width - len(value)))
        text.rstrip()
        return text

    def print(self) -> None:
        self.console.print(self.line())
        self.printed = time.monotonic()
        self.pending = False
