"""A live terminal dashboard for a training run.

Its layout follows the terminal dashboard of PufferLib
(https://github.com/PufferAI/PufferLib): one fixed-width box with the run, its
speed and its losses side by side, the episode statistics below, dimmed units,
and a single line when the terminal is too narrow. Its colors are boonta's own. When output is not a
terminal, it prints one plain line per epoch instead.
"""

import atexit
import signal
import sys
import threading
import time
from datetime import timedelta

import jax
import numpy as np
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text as RichText
from rich.theme import Theme

from boonta.artisans import Metrics, Text
from boonta.utils import PyTree

WIDTH = 80
SPEEDS = (
    ("Training", "monitor/SPS"),
    ("Environment", "environment/SPS"),
    ("Rollout", "rollout/SPS"),
    ("Update", "update/SPS"),
)
HEADER_GROUPS = ("monitor", "gpu", "cpu", "summary")
SPEED_GROUPS = ("environment", "rollout", "update")
EPISODE_GROUP = "training"
# boonta's palette, from the website's docs/site.css. Values use the
# terminal's own color, so the dashboard reads on light and dark terminals.
THEME = Theme(
    {
        "boonta.name": "bold rgb(198,108,58)",
        "boonta.heading": "bold",
        "boonta.group": "bold rgb(162,162,42)",
        "boonta.label": "rgb(150,143,136)",
        "boonta.unit": "rgb(110,104,98)",
        "boonta.border": "rgb(90,90,90)",
        "progress.elapsed": "rgb(150,143,136)",
        "progress.remaining": "rgb(150,143,136)",
        "bar.complete": "rgb(198,108,58)",
        "bar.finished": "rgb(72,160,72)",
        "bar.back": "rgb(64,59,55)",
    }
)


def _uncover() -> None:
    stream = sys.__stdout__
    if stream is not None and not stream.closed:
        stream.write("\x1b[?25h")
        stream.flush()


def abbreviate(value: float) -> str:
    for suffix in ("", "K", "M", "B"):
        if abs(value) < 1000:
            return f"{value:.1f}{suffix}" if suffix else f"{value:.0f}"
        value /= 1000
    return f"{value:.1f}T"


def number(value: float) -> str:
    if value != 0 and abs(value) < 0.001:
        return f"{value:.2e}"
    if abs(value) >= 10_000:
        return abbreviate(value)
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.3f}"


def cell(value: str) -> RichText:
    """A value with its unit letters dimmed."""
    text = RichText(justify="right")
    numeric = any(character.isdigit() for character in value)
    for character in value:
        text.append(character, style="boonta.unit" if numeric and character in "%KMBTGs" else "")
    return text


class DashboardLogger:
    def __init__(
        self,
        total_timesteps=0,
        refresh_per_second=10,
        summary=None,
        num_epochs=None,
        max_rows=10,
        **kwargs,
    ):
        if jax.process_index() != 0:
            return
        self.summary = {**(summary or {})}
        self.total_timesteps = total_timesteps
        self.num_epochs = num_epochs
        self.max_rows = max_rows
        self.generations = {}
        self.metrics = {}
        self.step = 0
        self.start = time.monotonic()

        self.console = Console(theme=THEME)
        self.progress = Progress(
            TimeElapsedColumn(),
            BarColumn(bar_width=None),
            TimeRemainingColumn(),
            expand=True,
            console=self.console,
        )
        self.task = self.progress.add_task("", total=total_timesteps or None)

        self.live = None
        if self.console.is_terminal:
            self.live = Live(
                self,
                console=self.console,
                refresh_per_second=refresh_per_second,
                transient=False,
            )
            self.live.start()
        atexit.register(_uncover)
        if threading.current_thread() is threading.main_thread():
            for received in (signal.SIGINT, signal.SIGTERM):
                previous = signal.getsignal(received)
                signal.signal(received, self.interrupted(previous))

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        step = int(np.asarray(steps).max())
        metrics = {key: float(np.mean([np.mean(row) for row in value])) for key, value in data.items()}
        self.metrics = {**self.metrics, **metrics} if step == self.step else metrics
        self.step = step
        self.progress.update(self.task, completed=step)
        if self.live is not None:
            self.live.refresh()
        else:
            self.console.print(self.line(), soft_wrap=True)

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if isinstance(artifact, Metrics):
            self.log({k: np.reshape(v, (1, 1)) for k, v in artifact.data.items()}, steps=step)
        if jax.process_index() == 0 and isinstance(artifact, Text):
            self.generations[artifact.name] = artifact.data
            if self.live is not None:
                self.live.refresh()

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        for key, value in data.items():
            self.summary[key] = abbreviate(float(value)) if np.isscalar(value) else value

    def interrupted(self, previous):
        def handle(received, frame):
            _uncover()
            if callable(previous):
                previous(received, frame)
            elif previous == signal.SIG_IGN:
                return
            elif received == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + received)

        return handle

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.live is not None:
            self.live.stop()
            self.console.show_cursor(True)
        _uncover()
        atexit.unregister(_uncover)

    def epoch(self) -> str:
        if not (self.total_timesteps and self.num_epochs):
            return ""
        done = round(self.step * self.num_epochs / self.total_timesteps)
        return f"{done}/{self.num_epochs}"

    def line(self) -> str:
        """One plain line per epoch, for logs that are not a terminal."""
        parts = [f"step {abbreviate(self.step)}"]
        if self.total_timesteps:
            parts[0] += f"/{abbreviate(self.total_timesteps)}"
        if self.epoch():
            parts.append(f"epoch {self.epoch()}")
        if "monitor/SPS" in self.metrics:
            parts.append(f"{abbreviate(self.metrics['monitor/SPS'])} SPS")
        parts += [f"{name} {number(value)}" for name, value in self.episode_statistics()[:2]]
        parts.append(f"{timedelta(seconds=int(time.monotonic() - self.start))} elapsed")
        return " · ".join(parts)

    def episode_statistics(self) -> list[tuple[str, float]]:
        return [
            (key.split("/", 1)[1], value)
            for key, value in self.metrics.items()
            if key.startswith(f"{EPISODE_GROUP}/") and not key.endswith("/SPS")
        ]

    def losses(self) -> list[tuple[str, float]]:
        hidden = (*HEADER_GROUPS, *SPEED_GROUPS, EPISODE_GROUP)
        return [
            (key, value)
            for key, value in self.metrics.items()
            if "/" in key and key.split("/", 1)[0] not in hidden
        ]

    def header(self) -> Table:
        usage = RichText()
        for label, key, scale, unit in (
            ("GPU", "gpu/utilization", 100, "%"),
            ("VRAM", "gpu/memory_consumption", 1, "G"),
            ("RAM", "cpu/memory_consumption", 1, "G"),
        ):
            if key in self.metrics and (label != "VRAM" or "gpu/utilization" in self.metrics):
                value = self.metrics[key] * scale
                usage.append(f"  {label} ", style="boonta.label")
                usage.append_text(cell(f"{value:.0f}{unit}" if unit == "%" else f"{value:.1f}{unit}"))
        grid = Table.grid(expand=True)
        grid.add_column(justify="left")
        grid.add_column(justify="right")
        grid.add_row(RichText("boonta", style="boonta.name"), usage)
        return grid

    def columns(self) -> Table:
        run = [(key, str(value)) for key, value in self.summary.items()]
        run += [(key.split("/", 1)[1], number(value)) for key, value in self.metrics.items() if key.startswith("summary/")]
        run.append(("Steps", abbreviate(self.step)))
        if self.epoch():
            run.append(("Epoch", self.epoch()))
        speed = [(label, abbreviate(self.metrics[key])) for label, key in SPEEDS if key in self.metrics]
        if "monitor/compilation_time" in self.metrics:
            speed.append(("Compile", f"{self.metrics['monitor/compilation_time']:.0f}s"))
        losses = []
        for key, value in self.losses():
            group, name = key.split("/", 1)
            if not losses or losses[-1][2] != group:
                losses.append((group, "", group))
            losses.append((f"  {name}", number(value), group))
        if len(losses) > self.max_rows:
            losses = [*losses[: self.max_rows - 1], (f"+{len(losses) - self.max_rows + 1} more", "", "")]
        losses = [(label, value) for label, value, _ in losses]

        grid = Table.grid(padding=(0, 1), expand=True)
        for width, justify in ((11, "left"), (14, "right"), (11, "left"), (6, "right"), (18, "left"), (8, "right")):
            grid.add_column(width=width, justify=justify)
        heads = [("Run", ""), ("Speed", "SPS"), ("Losses", "")]
        grid.add_row(*(item for label, unit in heads for item in (RichText(label, style="boonta.heading"), RichText(unit, style="boonta.unit"))))
        for index in range(max(len(run), len(speed), len(losses))):
            row = []
            for entries in (run, speed, losses):
                label, value = entries[index] if index < len(entries) else ("", "")
                heading = entries is losses and label and not label.startswith(("  ", "+"))
                row += [RichText(label, style="boonta.group" if heading else "boonta.label"), cell(value)]
            grid.add_row(*row)
        return grid

    def statistics(self) -> Table:
        grid = Table.grid(padding=(0, 1), expand=True)
        for width, justify in ((24, "left"), (10, "right"), (24, "left"), (10, "right")):
            grid.add_column(width=width, justify=justify)
        grid.add_row(RichText("Episodes", style="boonta.heading"), "", "", "")
        entries = self.episode_statistics()[: 2 * self.max_rows]
        for index in range(0, len(entries), 2):
            row = []
            for name, value in entries[index : index + 2]:
                row += [RichText(name, style="boonta.label"), cell(number(value))]
            grid.add_row(*row)
        return grid

    def generations_table(self) -> Table:
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(width=18, style="boonta.label")
        grid.add_column(overflow="ellipsis", no_wrap=True)
        for name, text in self.generations.items():
            grid.add_row(name, " ".join(text.split()))
        return grid

    def __rich__(self):
        if self.console.width < WIDTH:
            line = RichText(self.line(), no_wrap=True)
            line.truncate(self.console.width, overflow="ellipsis")
            return line
        parts = [self.header(), "", self.columns()]
        if self.episode_statistics():
            parts += ["", self.statistics()]
        if self.generations:
            parts += ["", self.generations_table()]
        parts += ["", self.progress]
        return Panel(Group(*parts), box=box.ROUNDED, width=WIDTH, padding=(0, 1), border_style="boonta.border")
