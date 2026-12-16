import math
from functools import partial

import flashbax as fbx
import jax
from flashbax.buffers.trajectory_buffer import (
    Experience,
    TrajectoryBuffer,
    TrajectoryBufferSample,
    TrajectoryBufferState,
)
from flashbax.buffers.trajectory_buffer import add as add_rows
from flashbax.buffers.trajectory_buffer import sample as sample_rows
from jax.experimental.layout import Layout, with_layout_constraint

from boonta.utils.typing import Key


def add(state: TrajectoryBufferState, experience: Experience) -> TrajectoryBufferState:
    state = add_rows(state, experience)
    return state.replace(
        experience=jax.tree.map(
            lambda leaf: with_layout_constraint(leaf, Layout(tuple(range(leaf.ndim)))),
            state.experience,
        )
    )


def sample(
    state: TrajectoryBufferState,
    key: Key,
    batch_size: int,
    sequence_length: int,
    period: int,
) -> TrajectoryBufferSample:
    leaf, *_ = jax.tree.leaves(state.experience)
    rows, *_ = leaf.shape
    blocks = math.gcd(batch_size, rows)
    experience = jax.tree.map(
        lambda leaf: leaf.reshape(blocks, rows // blocks, *leaf.shape[1:]),
        state.experience,
    )

    def block(experience, key):
        return sample_rows(
            state.replace(experience=experience),
            key,
            batch_size // blocks,
            sequence_length,
            period,
        ).experience

    experience = jax.vmap(block)(experience, jax.random.split(key, blocks))
    return TrajectoryBufferSample(
        experience=jax.tree.map(
            lambda leaf: leaf.reshape(batch_size, *leaf.shape[2:]), experience
        )
    )


def make_blockwise_buffer(**kwargs) -> TrajectoryBuffer:
    buffer = fbx.make_trajectory_buffer(**kwargs)
    return buffer.replace(add=add, sample=partial(sample, **buffer.sample.keywords))
