import math

import jax
import jax.numpy as jnp
import lox

from .axis import (
    add_batch_axis,
    add_feature_axis,
    add_time_axis,
    broadcast,
    concatenate,
    flatten,
    place,
    remove_batch_axis,
    remove_feature_axis,
    remove_time_axis,
    take,
)
from .checkpoint import (
    filter_tree,
    load_checkpoint,
    resolve_checkpoint,
    resolve_checkpoints,
    save_checkpoint,
)
from .ema import EMA
from .gradient_noise import LogGradientNoiseState, log_gradient_noise
from .huggingface import (
    load_config,
    load_gemma,
    load_pi0,
    load_qwen3,
    load_siglip,
    load_template,
    load_tokenizer,
    load_vocab,
    load_weights,
)
from .sharding import get_partition_spec, mesh
from .typing import Array, Key, PyTree

__all__ = [
    "EMA",
    "LogGradientNoiseState",
    "PyTree",
    "add_batch_axis",
    "add_feature_axis",
    "add_time_axis",
    "broadcast",
    "canonicalize_dtype",
    "concatenate",
    "conditional_update",
    "filter_tree",
    "flatten",
    "load_checkpoint",
    "resolve_checkpoint",
    "resolve_checkpoints",
    "save_checkpoint",
    "load_config",
    "load_gemma",
    "load_pi0",
    "load_qwen3",
    "load_siglip",
    "load_template",
    "load_tokenizer",
    "load_vocab",
    "load_weights",
    "log_gradient_noise",
    "log_schedule",
    "mesh",
    "get_partition_spec",
    "permute",
    "place",
    "remove_batch_axis",
    "remove_feature_axis",
    "remove_time_axis",
    "take",
]


def canonicalize_dtype(dtype):
    return jax.dtypes.canonicalize_dtype(dtype)


def conditional_update(new_tensors, old_tensors, condition):
    return jax.tree.map(
        lambda new, old: jnp.where(condition, new, old), new_tensors, old_tensors
    )


def log_schedule(schedule, prefix):
    def wrapped(count):
        value = schedule(count)
        lox.log({prefix: value})
        return value

    return wrapped


def _permute_epoch(key: Key, num_blocks: int, num_minibatches: int) -> Array:
    indices = jnp.broadcast_to(
        jnp.arange(num_minibatches, dtype=jnp.int32), (num_blocks, num_minibatches)
    )
    if num_minibatches <= 1:
        return indices.T
    draws = jax.random.uniform(key, (num_blocks, num_minibatches - 1))
    positions = jnp.arange(num_minibatches, dtype=jnp.int32)
    for i in range(num_minibatches - 1, 0, -1):
        j = jnp.minimum((draws[:, i - 1 : i] * (i + 1)).astype(jnp.int32), i)
        current = indices[:, i : i + 1]
        picked = jnp.take_along_axis(indices, j, axis=1)
        indices = jnp.where(
            positions == i, picked, jnp.where(positions == j, current, indices)
        )
    return indices.T


def permute(
    key: Key,
    num_blocks: int,
    num_minibatches: int,
    num_epochs: float | int = 1,
) -> Array:
    if num_epochs <= 0:
        raise ValueError(f"Expected num_epochs > 0, got {num_epochs}.")
    num_updates = max(int(num_epochs * num_minibatches), 1)
    num_passes = math.ceil(num_updates / num_minibatches)
    keys = jax.random.split(key, num_passes)
    return jax.vmap(lambda k: _permute_epoch(k, num_blocks, num_minibatches))(
        keys
    ).reshape(num_passes * num_minibatches, num_blocks)[:num_updates]
