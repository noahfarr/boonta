import dataclasses
import os
import re
import shlex
import shutil
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from flax import serialization

REMOTE = re.compile(r"^(?P<host>[A-Za-z0-9_.@-]{2,}):(?P<path>(?!//).+)$")
LATEST = (
    'd={path}; [ -d "$d/checkpoints/latest" ] && d="$d/checkpoints/latest"; '
    '[ -d "$d/latest" ] && d="$d/latest"; '
    'if [ -d "$d" ]; then s=$(ls "$d" | grep -E "^[0-9]+$" | sort -n | tail -1); [ -n "$s" ] && d="$d/$s"; fi; '
    'cd "$d" 2>/dev/null && pwd -P || echo "$d"'
)
_DROP = object()


def _children(node):
    if isinstance(node, dict):
        return list(node.items())
    if isinstance(node, SimpleNamespace):
        return list(vars(node).items())
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        paths, _ = jax.tree_util.tree_flatten_with_path(
            node, is_leaf=lambda child: child is not node
        )
        keys = [
            path[0].name
            for path, _ in paths
            if path and isinstance(path[0], jax.tree_util.GetAttrKey)
        ]
        if keys:
            return [(key, getattr(node, key)) for key in keys]
    return None


def _is_prefix(path: str, pattern: str) -> bool:
    if pattern.startswith(f"{path}."):
        return True
    if any(char in pattern for char in "*?["):
        parts = path.split(".")
        pattern_parts = pattern.split(".")
        if len(parts) < len(pattern_parts) and all(
            fnmatchcase(part, pat) for part, pat in zip(parts, pattern_parts)
        ):
            return True
        if "*" in pattern_parts[0] and len(pattern_parts) > 1:
            return True
    return False


def _split_fields(fields):
    if fields is None:
        return None, ()
    patterns = tuple(fields)
    include = tuple(pat for pat in patterns if not pat.startswith("-"))
    exclude = tuple(pat[1:] for pat in patterns if pat.startswith("-"))
    return (include or None), exclude


def filter_tree(tree, fields=None, *, strict: bool = False):
    if fields is None:
        return tree
    if not fields:
        return {}
    include, exclude = _split_fields(fields)
    matched = set()

    def visit(node, prefix: str, included: bool):
        if prefix and any(fnmatchcase(prefix, pat) for pat in exclude):
            return _DROP
        if not included and prefix:
            hits = [pat for pat in include if fnmatchcase(prefix, pat)]
            if hits:
                matched.update(hits)
                included = True
        if included and not exclude:
            return node
        kids = _children(node)
        if kids is None:
            return node if included else _DROP
        out = {}
        for key, value in kids:
            child = f"{prefix}.{key}" if prefix else key
            if not included and not any(
                fnmatchcase(child, pat) or _is_prefix(child, pat) for pat in include
            ):
                continue
            if value is None and not strict and not included:
                continue
            kept = visit(value, child, included)
            if kept is not _DROP:
                out[key] = kept
        return out if out or included else _DROP

    result = visit(tree, "", include is None)
    if strict and include is not None:
        missing = [pat for pat in include if pat not in matched]
        if missing:
            raise KeyError(f"The checkpoint has no fields matching {missing}.")
    return {} if result is _DROP else result


def _without_empty(tree):
    return jax.tree.map(
        lambda leaf: None if getattr(leaf, "size", 1) == 0 else leaf, tree
    )


def remote_parts(path):
    match = REMOTE.match(str(path))
    if match is None or Path(str(path)).exists():
        return None
    return match["host"], match["path"]


def _pull_ssh(host: str, path: str) -> Path:
    quoted = (
        '"$HOME"/' + shlex.quote(path[2:])
        if path.startswith("~/")
        else shlex.quote(path)
    )
    found = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, LATEST.format(path=quoted)],
        capture_output=True,
        text=True,
    )
    remote = (
        found.stdout.strip().splitlines()[-1]
        if found.returncode == 0 and found.stdout.strip()
        else None
    )
    if remote is None:
        raise RuntimeError(
            f"Could not reach {host}:{path} over ssh: {found.stderr.strip()}"
        )
    cache = Path(os.environ.get("BOONTA_CACHE", "~/.cache/boonta")).expanduser()
    target = cache / "checkpoints" / host / remote.lstrip("/")
    if (target / ".complete").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    print(f"pulling {host}:{remote} to {target}", file=sys.stderr)
    copy = (
        ["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{host}:{remote}/", f"{target}/"]
        if shutil.which("rsync")
        else ["scp", "-r", "-o", "BatchMode=yes", f"{host}:{remote}/.", str(target)]
    )
    done = subprocess.run(copy, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"Could not copy {host}:{remote}: {done.stderr.strip()}")
    (target / ".complete").touch()
    return target


def _pull_hf(uri: str) -> Path:
    from huggingface_hub import snapshot_download

    parts = uri.removeprefix("hf://").strip("/").split("/")
    repo_types = {"datasets": "dataset", "spaces": "space", "models": "model"}
    repo_type = repo_types.get(parts[0], "model")
    if parts[0] in repo_types:
        parts = parts[1:]
    if len(parts) < 2:
        raise ValueError(f"Invalid Hugging Face checkpoint URI {uri!r}.")
    repo_id = "/".join(parts[:2])
    subpath = "/".join(parts[2:])
    allow = [f"{subpath}/**", subpath] if subpath else None
    local = Path(snapshot_download(repo_id, repo_type=repo_type, allow_patterns=allow))
    return local / subpath if subpath else local


def resolve_checkpoint(path):
    if path is None:
        return None
    *_, latest = resolve_checkpoints(path)
    return latest


def resolve_checkpoints(path):
    text = str(path)
    if text.startswith("hf://"):
        held = _pull_hf(text)
    elif (parts := remote_parts(text)) is not None:
        held = _pull_ssh(*parts)
    else:
        held = Path(text)
    for sub in ("checkpoints/latest", "latest"):
        if (held / sub).is_dir():
            held = held / sub
            break
    if not held.is_dir():
        return [str(held)]
    steps = sorted(
        (item for item in held.iterdir() if item.name.isdigit()),
        key=lambda item: int(item.name),
    )
    return [str(step) for step in steps] or [str(held)]


def save_checkpoint(
    path,
    data,
    fields=None,
    *,
    active_processes=None,
    barrier_sync_key_prefix: str | None = None,
) -> Path:
    import orbax.checkpoint as ocp

    directory = Path(path).resolve()
    filtered = filter_tree(data, fields)
    options = ocp.options.MultiprocessingOptions(
        active_processes=active_processes,
        barrier_sync_key_prefix=barrier_sync_key_prefix,
    )
    with ocp.StandardCheckpointer(multiprocessing_options=options) as checkpointer:
        checkpointer.save(directory, _without_empty(filtered))
        checkpointer.wait_until_finished()
    return directory


def load_checkpoint(path, target=None, fields=None):
    if path is None:
        return target
    resolved = Path(resolve_checkpoint(path))
    if not resolved.exists():
        raise FileNotFoundError(f"Found no checkpoint at {resolved}.")

    include, exclude = _split_fields(fields)

    def align(wanted, node, prefix: str = ""):
        if isinstance(wanted, dict):
            if isinstance(node, dict):
                partial_ok = not prefix or (
                    include is not None
                    and any(_is_prefix(prefix, pat) for pat in include)
                )
                if not partial_ok:
                    expected = {
                        k
                        for k in node
                        if not any(fnmatchcase(f"{prefix}.{k}", pat) for pat in exclude)
                    }
                    if set(wanted) != expected:
                        raise ValueError(
                            f"The checkpoint keys at {prefix} do not match: {set(wanted)} != {expected}."
                        )
                return {
                    k: align(v, node[k], f"{prefix}.{k}" if prefix else k)
                    for k, v in wanted.items()
                }
            if dataclasses.is_dataclass(node) and not isinstance(node, type):
                return {
                    k: align(v, getattr(node, k), f"{prefix}.{k}" if prefix else k)
                    for k, v in wanted.items()
                }
        return node

    def merge(restored, node):
        if isinstance(restored, dict):
            if isinstance(node, dict):
                return {**node, **{k: merge(v, node[k]) for k, v in restored.items()}}
            if hasattr(node, "replace"):
                return node.replace(
                    **{k: merge(v, getattr(node, k)) for k, v in restored.items()}
                )
        return restored

    if not resolved.is_dir():
        raw = filter_tree(
            serialization.msgpack_restore(resolved.read_bytes()),
            fields,
            strict=True,
        )
        if target is None:
            return raw
        template = align(raw, target)
        restored = jax.tree.map(
            lambda leaf, ref: (
                jax.device_put(jnp.asarray(leaf, ref.dtype), ref.sharding)
                if isinstance(ref, jax.Array)
                else leaf
            ),
            serialization.from_state_dict(template, raw),
            template,
        )
        return merge(restored, target)

    import orbax.checkpoint as ocp

    item = (
        resolved / "default"
        if (resolved / "default" / "_METADATA").exists()
        else resolved
    )
    if not (item / "_METADATA").exists():
        raise FileNotFoundError(f"Found no Orbax checkpoint under {resolved}.")
    item = item.resolve()

    meta = ocp.StandardCheckpointHandler().metadata(item).tree
    filtering = fields is not None
    wanted = filter_tree(meta, fields, strict=True) if filtering else meta

    if target is None:
        if not filtering:
            with ocp.StandardCheckpointer() as checkpointer:
                return checkpointer.restore(item)
        with ocp.PyTreeCheckpointer() as checkpointer:
            return checkpointer.restore(
                item,
                args=ocp.args.PyTreeRestore(
                    wanted,
                    restore_args=ocp.checkpoint_utils.construct_restore_args(wanted),
                    partial_restore=True,
                ),
            )

    template = align(wanted, target)
    clean = _without_empty(template)
    if not filtering:
        with ocp.StandardCheckpointer() as checkpointer:
            restored = checkpointer.restore(item, target=clean)
    else:
        if set(ocp.tree.to_flat_dict(wanted)) != set(ocp.tree.to_flat_dict(clean)):
            raise ValueError(
                f"The checkpoint structure does not match fields={fields!r}."
            )
        with ocp.PyTreeCheckpointer() as checkpointer:
            restored = checkpointer.restore(
                item,
                args=ocp.args.PyTreeRestore(
                    clean,
                    restore_args=ocp.checkpoint_utils.construct_restore_args(clean),
                    partial_restore=True,
                ),
            )
    restored = jax.tree.map(
        lambda kept, leaf: leaf if kept is None else kept,
        restored,
        template,
        is_leaf=lambda leaf: leaf is None,
    )
    return merge(restored, target)
