import datetime
import re
import shlex
import shutil
from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf

SKIP = ("hydra", "loggers", "artisans", "search_space")
DROPPED_OVERRIDES = (
    "logger",
    "loggers",
    "artisan",
    "artisans",
    "seed",
    "num_steps",
    "num_epochs",
    "num_processes",
    "checkpoint",
    "metric",
    "hydra",
)


def span(widths) -> int:
    return sum(width + 2 for width in widths) + len(widths) + 1


def borders(widths) -> set[int]:
    positions, offset = set(), 1
    for width in widths[:-1]:
        offset += width + 2
        positions.add(offset)
        offset += 1
    return positions


def seam(above, below, width, left, right, fill="─", down="┬", cross="┼", up="┴"):
    marks = {index: up for index in above}
    marks.update({index: cross if index in above else down for index in below})
    return left + "".join(marks.get(index, fill) for index in range(1, width - 1)) + right


def sizes(head, body, footer) -> list[int]:
    rows = body + ([footer] if footer else [])
    return [max(len(row[i]) for row in rows + [head]) for i in range(len(head))]


def panel(head, body, footer, aligned, minimum: int = 0) -> list[str]:
    widths = sizes(head, body, footer)
    widths[-1] += max(0, minimum - span(widths))
    width, edges = span(widths), borders(widths)

    def line(cells, edge="│"):
        packed = [
            cell.rjust(size) if index in aligned else cell.ljust(size)
            for index, (cell, size) in enumerate(zip(cells, widths))
        ]
        return f"{edge} " + f" {edge} ".join(packed) + f" {edge}"

    lines = [
        seam(set(), edges, width, "┏", "┓", "━", "┳"),
        line(head, "┃"),
        seam(edges, edges, width, "┡", "┩", "━", cross="╇"),
    ]
    lines.extend(line(row) for row in body)
    if footer:
        lines.append(seam(edges, edges, width, "├", "┤"))
        lines.append(line(footer))
    lines.append(seam(edges, set(), width, "└", "┘"))
    return lines


def flatten(cfg, prefix: str = "") -> list[tuple[str, str]]:
    rows = []
    for key, value in cfg.items():
        if key in SKIP or str(key).startswith("_"):
            continue
        name = f"{prefix}{key}"
        if isinstance(value, DictConfig):
            rows.extend(flatten(value, f"{name}."))
        elif not OmegaConf.is_list(value):
            rows.append((name, str(value)))
    return rows


def prune(rows) -> list[tuple[str, str]]:
    seen = {key: value for key, value in rows}
    return [
        (key, value)
        for key, value in rows
        if not any(
            key.endswith(f".{other}") and seen[other] == value
            for other in seen
            if other != key
        )
    ]


def settings(rows) -> list[str]:
    groups = {"run": []}
    for key, value in rows:
        head, _, tail = key.partition(".")
        groups.setdefault(head if tail else "run", []).append((tail or head, value))

    for name, entries in list(groups.items()):
        if name != "run" and len(entries) == 1:
            groups["run"].append((f"{name}.{entries[0][0]}", entries[0][1]))
            del groups[name]

    body = []
    for name, entries in groups.items():
        body.append((name, ""))
        body.extend((f"  {key}", value) for key, value in entries)
    return ("setting", "value"), body, None, set()


def brief(cfg) -> None:
    head, body, footer, aligned = settings(prune(flatten(cfg)))
    width = max(span(sizes(head, body, footer)), shutil.get_terminal_size().columns)
    lines = ["", *panel(head, body, footer, aligned, width), ""]
    print("\n".join(lines), flush=True)


def debrief(cfg, run_dir, overrides, step: int, score: float, duration: float) -> None:
    has_checkpoint = (Path(run_dir) / "checkpoints").is_dir()
    rows = [
        ("steps", f"{step:,}"),
        (str(cfg.metric), f"{score:.4g}" if np.isfinite(score) else "n/a"),
        ("time", str(datetime.timedelta(seconds=int(duration)))),
        ("run", str(run_dir)),
        ("checkpoint", "saved" if has_checkpoint else "not saved"),
    ]
    lines = panel(("finished", "value"), rows, None, set(), shutil.get_terminal_size().columns)
    if has_checkpoint:
        overrides = [
            override
            for override in overrides
            if re.split(r"[./=]", override.lstrip("+~"))[0] not in DROPPED_OVERRIDES
        ]
        command = "boonta evaluate " + shlex.join([f"checkpoint={run_dir}", *overrides])
        lines += ["", "evaluate this run with", "", f"  {command}"]
    else:
        lines += [
            "",
            "no checkpoint was saved, so there is nothing to evaluate",
            "train again with logger=[dashboard,orbax] artisan=checkpoint to keep one",
        ]
    print("\n".join(["", *lines, ""]), flush=True)
