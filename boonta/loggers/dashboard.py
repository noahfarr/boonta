"""A live terminal dashboard for a training run.

Its layout follows the terminal dashboard of PufferLib
(https://github.com/PufferAI/PufferLib): one fixed-width box with the run, its
speed and the system's use side by side, then every other logged group, all
shown the same way,
dimmed labels and units, and a single line when the terminal is too narrow.
It is monochrome. When output is not a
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
# The system monitor's keys, shown in the System column.
SYSTEM = (
    ("GPU", "gpu/utilization", "percent"),
    ("VRAM", "gpu/memory_consumption", "G"),
    ("Power", "gpu/power_consumption", "W"),
    ("CPU", "cpu/utilization", "percent"),
    ("RAM", "cpu/memory_consumption", "G"),
    ("Overhead", "monitor/overhead", "s"),
)
COMPILE = "monitor/compilation_time"
# Monochrome, in the terminal's own colors, so it reads on light and dark
# terminals: bold headings, dimmed labels and units, plain values.
THEME = Theme(
    {
        "boonta.name": "bold",
        "boonta.heading": "bold",
        "boonta.label": "dim",
        "boonta.unit": "bright_black",
        "boonta.border": "bright_black",
        "progress.elapsed": "dim",
        "progress.remaining": "dim",
        "bar.complete": "default",
        "bar.finished": "default",
        "bar.back": "bright_black",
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
        text.append(character, style="boonta.unit" if numeric and character in "%KMBTGsW" else "")
    return text


class DashboardLogger:
    def __init__(
        self,
        total_timesteps=0,
        refresh_per_second=10,
        summary=None,
        num_epochs=None,
        max_rows=8,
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
        groups = self.groups()
        if groups:
            parts += [f"{name} {number(value)}" for name, value in next(iter(groups.values()))[:2]]
        parts.append(f"{timedelta(seconds=int(time.monotonic() - self.start))} elapsed")
        return " · ".join(parts)

    def groups(self) -> dict[str, list[tuple[str, float]]]:
        """Every logged group, in logged order, without the keys the header,
        the run and the speed columns already show."""
        shown = {key for _, key in SPEEDS} | {key for _, key, _ in SYSTEM} | {COMPILE}
        groups = {}
        for key, value in self.metrics.items():
            if key in shown or "/" not in key or key.startswith("summary/"):
                continue
            group, name = key.split("/", 1)
            groups.setdefault(group, []).append((name, value))
        return groups

    def system(self) -> list[tuple[str, str]]:
        entries = []
        for label, key, unit in SYSTEM:
            if key not in self.metrics or (label == "VRAM" and "gpu/utilization" not in self.metrics):
                continue
            value = self.metrics[key]
            if unit == "percent":
                entries.append((label, f"{100 * value:.0f}%"))
            elif unit == "s":
                entries.append((label, f"{value:.1f}s"))
            elif unit == "W":
                entries.append((label, f"{value:.0f}W"))
            else:
                entries.append((label, f"{value:.1f}{unit}"))
        return entries

    def columns(self) -> Table:
        run = [(key, str(value)) for key, value in self.summary.items()]
        run += [(key.split("/", 1)[1], number(value)) for key, value in self.metrics.items() if key.startswith("summary/")]
        run.append(("Steps", abbreviate(self.step)))
        if self.epoch():
            run.append(("Epoch", self.epoch()))
        speed = [(label, abbreviate(self.metrics[key])) for label, key in SPEEDS if key in self.metrics]
        if COMPILE in self.metrics:
            speed.append(("Compile", f"{self.metrics[COMPILE]:.0f}s"))
        system = self.system()

        grid = Table.grid(padding=(0, 1), expand=True)
        for width, justify in ((11, "left"), (16, "right"), (11, "left"), (7, "right"), (9, "left"), (9, "right")):
            grid.add_column(width=width, justify=justify)
        heads = [("Run", ""), ("Speed", "SPS"), ("System", "")]
        grid.add_row(*(item for label, unit in heads for item in (RichText(label, style="boonta.heading"), RichText(unit, style="boonta.unit"))))
        for index in range(max(len(run), len(speed), len(system))):
            row = []
            for entries in (run, speed, system):
                label, value = entries[index] if index < len(entries) else ("", "")
                row += [RichText(label, style="boonta.label"), cell(value)]
            grid.add_row(*row)
        return grid

    def group_table(self, name: str, entries: list[tuple[str, float]]) -> Table:
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(ratio=1, justify="left")
        grid.add_column(width=10, justify="right")
        grid.add_row(RichText(name, style="boonta.heading"), "")
        if len(entries) > self.max_rows:
            hidden = len(entries) - self.max_rows + 1
            entries = entries[: self.max_rows - 1]
        else:
            hidden = 0
        for label, value in entries:
            grid.add_row(RichText(label, style="boonta.label", overflow="ellipsis", no_wrap=True), cell(number(value)))
        if hidden:
            grid.add_row(RichText(f"+{hidden} more", style="boonta.unit"), "")
        return grid

    def group_tables(self) -> list:
        groups = list(self.groups().items())
        rows = []
        for index in range(0, len(groups), 2):
            row = Table.grid(padding=(0, 2), expand=True)
            row.add_column(ratio=1)
            row.add_column(ratio=1)
            pair = [self.group_table(name, entries) for name, entries in groups[index : index + 2]]
            row.add_row(*pair, *([""] * (2 - len(pair))))
            rows += ["", row]
        return rows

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
        parts = [RichText("boonta", style="boonta.name"), "", self.columns(), *self.group_tables()]
        if self.generations:
            parts += ["", self.generations_table()]
        parts += ["", self.progress]
        return Panel(Group(*parts), box=box.ROUNDED, width=WIDTH, padding=(0, 1), border_style="boonta.border")
