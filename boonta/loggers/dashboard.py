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

from boonta.artifacts import Metrics, Text
from boonta.utils import PyTree

MIN_WIDTH, MAX_WIDTH = 80, 120
SPEEDS = (
    ("Overall", "monitor/SPS"),
    ("Environment", "environment/SPS"),
    ("Rollout", "rollout/SPS"),
    ("Update", "update/SPS"),
)
SYSTEM = (
    ("GPU", "gpu/utilization", "percent"),
    ("VRAM", "gpu/memory_consumption", "G"),
    ("Power", "gpu/power_consumption", "W"),
    ("CPU", "cpu/utilization", "percent"),
    ("RAM", "cpu/memory_consumption", "G"),
    ("Overhead", "monitor/overhead", "s"),
)
COMPILE = "monitor/compilation_time"
PALETTE = (
    "rgb(206,206,92)",
    "rgb(130,200,120)",
    "rgb(120,130,230)",
    "rgb(230,150,100)",
    "rgb(232,120,120)",
)
THEME = Theme(
    {
        "boonta.name": f"bold {PALETTE[0]}",
        **{
            f"boonta.heading.{index}": f"bold {color}"
            for index, color in enumerate(PALETTE)
        },
        **{f"boonta.value.{index}": color for index, color in enumerate(PALETTE)},
        "boonta.label": "dim",
        "boonta.unit": "bright_black",
        "boonta.border": "bright_black",
        "progress.elapsed": "dim",
        "progress.remaining": "dim",
        "bar.complete": PALETTE[0],
        "bar.finished": PALETTE[0],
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


def cell(value: str, style: str = "") -> RichText:
    text = RichText(justify="right")
    numeric = any(character.isdigit() for character in value)
    for character in value:
        text.append(
            character,
            style="boonta.unit" if numeric and character in "%KMBTGsW" else style,
        )
    return text


class DashboardLogger:
    def __init__(
        self,
        total_timesteps=0,
        refresh_per_second=1,
        print_interval=60.0,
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
        self.print_interval = print_interval
        self.printed = float("-inf")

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
        self.signals = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                handler = signal.getsignal(signum)
                self.signals[signum] = handler
                signal.signal(signum, self.interrupted(handler))

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        step = int(np.asarray(steps).max())
        metrics = {
            key: float(np.nanmean(arr))
            if np.isfinite(arr := np.asarray(value)).any()
            else float("nan")
            for key, value in data.items()
        }
        self.metrics = {**self.metrics, **metrics} if step == self.step else metrics
        self.step = step
        self.progress.update(self.task, completed=step)
        if self.live is None and time.monotonic() >= self.printed + self.print_interval:
            self.console.print(self.line(), soft_wrap=True)
            self.printed = time.monotonic()

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if isinstance(artifact, Metrics):
            self.log(artifact.data, steps=step)
        if jax.process_index() == 0 and isinstance(artifact, Text):
            self.generations[artifact.name] = artifact.data
            if self.live is not None:
                self.live.refresh()

    def log_summary(self, data: PyTree, **kwargs) -> None:
        if jax.process_index() != 0:
            return
        for key, value in data.items():
            self.summary[key] = (
                abbreviate(float(value)) if np.isscalar(value) else value
            )

    def interrupted(self, handler):
        def handle(signum, frame):
            _uncover()
            if callable(handler):
                handler(signum, frame)
            elif handler == signal.SIG_IGN:
                return
            elif signum == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + signum)

        return handle

    def finish(self) -> None:
        if jax.process_index() != 0:
            return
        if self.live is not None:
            self.live.stop()
            self.console.show_cursor(True)
        elif self.metrics:
            self.console.print(self.line(), soft_wrap=True)
        _uncover()
        atexit.unregister(_uncover)
        if threading.current_thread() is threading.main_thread():
            for signum, handler in self.signals.items():
                signal.signal(signum, handler)
            self.signals.clear()

    def epoch(self) -> str:
        if not (self.total_timesteps and self.num_epochs):
            return ""
        done = round(self.step * self.num_epochs / self.total_timesteps)
        return f"{done}/{self.num_epochs}"

    def line(self) -> str:
        parts = [f"step {abbreviate(self.step)}"]
        if self.total_timesteps:
            parts[0] += f"/{abbreviate(self.total_timesteps)}"
        if self.epoch():
            parts.append(f"epoch {self.epoch()}")
        if "monitor/SPS" in self.metrics:
            parts.append(f"{abbreviate(self.metrics['monitor/SPS'])} SPS")
        groups = self.groups()
        if groups:
            parts += [
                f"{name} {number(value)}"
                for name, value in next(iter(groups.values()))[:2]
            ]
        parts.append(f"{timedelta(seconds=int(time.monotonic() - self.start))} elapsed")
        return " · ".join(parts)

    def groups(self) -> dict[str, list[tuple[str, float]]]:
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
            if key not in self.metrics or (
                label == "VRAM" and "gpu/utilization" not in self.metrics
            ):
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

    def section(
        self,
        heading: str,
        entries: list[tuple[str, str]],
        unit: str = "",
        color: int = 0,
    ) -> Table:
        color %= len(PALETTE)
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(ratio=1, justify="left", no_wrap=True, overflow="ellipsis")
        grid.add_column(
            max_width=18, justify="right", no_wrap=True, overflow="ellipsis"
        )
        grid.add_row(
            RichText(heading, style=f"boonta.heading.{color}"),
            RichText(unit, style="boonta.unit"),
        )
        if len(entries) > self.max_rows:
            hidden = len(entries) - self.max_rows + 1
            entries = [*entries[: self.max_rows - 1], (f"+{hidden} more", "")]
        for label, value in entries:
            grid.add_row(
                RichText(label, style="boonta.label"),
                cell(value, f"boonta.value.{color}"),
            )
        return grid

    def sections(self) -> list[Table]:
        run = [(key, str(value)) for key, value in self.summary.items()]
        run += [
            (key.split("/", 1)[1], number(value))
            for key, value in self.metrics.items()
            if key.startswith("summary/")
        ]
        run.append(("Steps", abbreviate(self.step)))
        if self.epoch():
            run.append(("Epoch", self.epoch()))
        speed = [
            (label, abbreviate(self.metrics[key]))
            for label, key in SPEEDS
            if key in self.metrics
        ]
        if COMPILE in self.metrics:
            speed.append(("Compile", f"{self.metrics[COMPILE]:.0f}s"))
        sections = [
            self.section("Run", run, color=0),
            self.section("Speed", speed, "SPS", color=1),
            self.section("System", self.system(), color=2),
        ]
        sections += [
            self.section(
                name, [(label, number(value)) for label, value in entries], color=index
            )
            for index, (name, entries) in enumerate(self.groups().items(), start=3)
        ]
        return sections

    def rows(self) -> list:
        sections, rows = self.sections(), []
        for index in range(0, len(sections), 3):
            row = Table.grid(padding=(0, 2), expand=True)
            for _ in range(3):
                row.add_column(ratio=1)
            triple = sections[index : index + 3]
            row.add_row(*triple, *([""] * (3 - len(triple))))
            rows += [row, ""]
        return rows

    def generations_table(self) -> Table:
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(width=18, style="boonta.label")
        grid.add_column(overflow="ellipsis", no_wrap=True)
        for name, text in self.generations.items():
            grid.add_row(name, " ".join(text.split()))
        return grid

    def __rich__(self):
        if self.console.width < MIN_WIDTH:
            line = RichText(self.line(), no_wrap=True)
            line.truncate(self.console.width, overflow="ellipsis")
            return line
        parts = [RichText("boonta", style="boonta.name"), "", *self.rows()]
        if self.generations:
            parts += [self.generations_table(), ""]
        if self.total_timesteps:
            parts.append(self.progress)
        else:
            parts.pop()
        width = min(self.console.width, MAX_WIDTH)
        return Panel(
            Group(*parts),
            box=box.ROUNDED,
            width=width,
            padding=(0, 1),
            border_style="boonta.border",
        )
