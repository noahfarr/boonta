import jax
import jax.numpy as jnp
import lox

from .axis import (
    add_batch_axis,
    add_feature_axis,
    add_time_axis,
    broadcast,
    concatenate,
    remove_batch_axis,
    remove_feature_axis,
    remove_time_axis,
    flatten,
    place,
    take,
)
from .ema import EMA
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
from .checkpoint import filter_tree, load_checkpoint, resolve_checkpoint, save_checkpoint
from .sharding import get_partition_spec, mesh
from .typing import Array, Key, PyTree

__all__ = [
    "EMA",
    "add_batch_axis",
    "add_feature_axis",
    "add_time_axis",
    "broadcast",
    "canonicalize_dtype",
    "concatenate",
    "conditional_update",
    "filter_tree",
    "load_checkpoint",
    "resolve_checkpoint",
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
    "log_schedule",
    "mesh",
    "get_partition_spec",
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
