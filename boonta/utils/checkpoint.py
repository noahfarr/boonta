import dataclasses
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import serialization


def savable(tree):
    return jax.tree.map(
        lambda leaf: None if getattr(leaf, "size", 1) == 0 else leaf, tree
    )


def refill(saved, target):
    kept = iter(jax.tree.leaves(saved))
    return jax.tree.unflatten(
        jax.tree.structure(target),
        [
            (
                jnp.zeros(leaf.shape, leaf.dtype)
                if getattr(leaf, "size", 1) == 0
                else next(kept)
            )
            for leaf in jax.tree.leaves(target)
        ],
    )


REMOTE = re.compile(r"^(?P<host>[A-Za-z0-9_.@-]{2,}):(?P<path>(?!//).+)$")
LATEST = (
    'd={path}; [ -d "$d/checkpoints" ] && d="$d/checkpoints/latest"; '
    'if [ -d "$d" ]; then s=$(ls "$d" | grep -E "^[0-9]+$" | sort -n | tail -1); [ -n "$s" ] && d="$d/$s"; fi; '
    'cd "$d" 2>/dev/null && pwd -P || echo "$d"'
)


def remote_parts(path):
    match = REMOTE.match(str(path))
    if match is None or Path(str(path)).exists():
        return None
    return match["host"], match["path"]


def cache_directory():
    return (
        Path(os.environ.get("BOONTA_CACHE", "~/.cache/boonta")).expanduser()
        / "checkpoints"
    )


def quoted(path):
    return (
        '"$HOME"/' + shlex.quote(path[2:])
        if path.startswith("~/")
        else shlex.quote(path)
    )


def pull_checkpoint(host, path):
    ssh = ["ssh", "-o", "BatchMode=yes", host]
    found = subprocess.run(
        [*ssh, LATEST.format(path=quoted(path))], capture_output=True, text=True
    )
    remote = (
        found.stdout.strip().splitlines()[-1]
        if found.returncode == 0 and found.stdout.strip()
        else None
    )
    if remote is None:
        raise RuntimeError(
            f"could not reach {host}:{path} over ssh: {found.stderr.strip()}"
        )
    target = cache_directory() / host / remote.lstrip("/")
    if (target / ".complete").exists():
        return str(target)
    target.mkdir(parents=True, exist_ok=True)
    print(f"pulling {host}:{remote} to {target}", file=sys.stderr)
    if shutil.which("rsync"):
        copy = [
            "rsync",
            "-a",
            "-e",
            "ssh -o BatchMode=yes",
            f"{host}:{remote}/",
            f"{target}/",
        ]
    else:
        copy = ["scp", "-r", "-o", "BatchMode=yes", f"{host}:{remote}/.", str(target)]
    done = subprocess.run(copy, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"could not copy {host}:{remote}: {done.stderr.strip()}")
    (target / ".complete").touch()
    return str(target)


def localize(path):
    parts = remote_parts(path) if path is not None else None
    return pull_checkpoint(*parts) if parts else path


def split_fields(path):
    existing_path, fields = Path(path), []
    while not existing_path.exists() and existing_path != existing_path.parent:
        fields.insert(0, existing_path.name)
        existing_path = existing_path.parent
    if not existing_path.exists():
        return Path(path), []
    return existing_path, fields


def resolve_checkpoint(path):
    if path is None:
        return None
    path = localize(path)
    directory, fields = split_fields(path)
    if (directory / "checkpoints").is_dir():
        directory = directory / "checkpoints" / "latest"
    if directory.is_dir():
        steps = [item for item in directory.iterdir() if item.name.isdigit()]
        if steps:
            directory = max(steps, key=lambda item: int(item.name))
    return str(directory.joinpath(*fields))


def checkpoint_step(path):
    if path is None:
        return None
    for node in (Path(path), *Path(path).parents):
        if node.name.isdigit() and node.parent.parent.name == "checkpoints":
            return int(node.name)
    return None


def names_of(node):
    if isinstance(node, Mapping):
        return sorted(map(str, node))
    if dataclasses.is_dataclass(node):
        return [field.name for field in dataclasses.fields(node)]
    return []


def pick(node, fields):
    for field in fields:
        if isinstance(node, Mapping) and field in node:
            node = node[field]
        elif not isinstance(node, Mapping) and field in names_of(node):
            node = getattr(node, field)
        else:
            raise KeyError(f"no field {field!r} in the checkpoint; it holds {names_of(node)}")
    return node


def graft(node, fields, value):
    if not fields:
        return value
    field, *rest = fields
    if isinstance(node, Mapping):
        return {**node, field: graft(node[field], rest, value)}
    return node.replace(**{field: graft(getattr(node, field), rest, value)})


def restore_item(directory, node):
    import orbax.checkpoint as ocp

    return refill(ocp.StandardCheckpointer().restore(directory, target=savable(node)), node)


def load_checkpoint(path, target=None):
    if path is None:
        return target
    path, fields = split_fields(localize(path))
    if fields:
        if not (path / "_METADATA").exists():
            saved = sorted(item.name for item in path.iterdir() if (item / "_METADATA").exists())
            raise FileNotFoundError(
                f"{path / fields[0]} is not a saved checkpoint item; {path} holds {saved}"
            )
        template = getattr(target, path.name)
        restored = restore_item(os.path.abspath(str(path)), template)
        return target.replace(**{path.name: graft(template, fields, pick(restored, fields))})
    if not path.is_dir():
        data = path.read_bytes()
        if target is None:
            return serialization.msgpack_restore(data)
        return serialization.from_bytes(target, data)

    import orbax.checkpoint as ocp

    leaf = (path / "_METADATA").exists()
    if leaf and target is None:
        return ocp.StandardCheckpointer().restore(os.path.abspath(str(path)))
    items = [path]
    if not leaf:
        items = sorted(item for item in path.iterdir() if (item / "_METADATA").exists())
    if not items:
        raise FileNotFoundError(f"no checkpoint items under {path}")
    return target.replace(
        **{item.name: restore_item(os.path.abspath(str(item)), getattr(target, item.name)) for item in items}
    )
