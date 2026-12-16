import math
from functools import partial

import jax
import jax.numpy as jnp
from flashbax.buffers.trajectory_buffer import (
    TrajectoryBuffer,
    TrajectoryBufferState,
)
from flashbax.buffers.trajectory_buffer import add as add_rows
from flashbax.buffers.trajectory_buffer import sample as sample_rows
from jax.experimental.layout import Layout, with_layout_constraint

from boonta import Trajectory
from boonta.utils.typing import Key

from .episode_buffer import can_sample, init


def add(state: TrajectoryBufferState, trajectory: Trajectory) -> TrajectoryBufferState:
    steps = (
        jax.tree.map(lambda leaf: leaf[:-1], trajectory.timesteps),
        trajectory.actions,
        trajectory.aux,
    )
    state = add_rows(state, jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), steps))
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
) -> Trajectory:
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
    timesteps, actions, aux = jax.tree.map(
        lambda leaf: jnp.swapaxes(leaf.reshape(batch_size, *leaf.shape[2:]), 0, 1),
        experience,
    )
    return Trajectory(
        timesteps=timesteps,
        actions=jax.tree.map(lambda leaf: leaf[:-1], actions),
        aux=jax.tree.map(lambda leaf: leaf[:-1], aux),
    )


def make_blockwise_buffer(
    max_size: int,
    min_length: int,
    sample_batch_size: int,
    sample_sequence_length: int,
    period: int = 1,
) -> TrajectoryBuffer:
    return TrajectoryBuffer(
        init=partial(
            init,
            max_size=max_size,
            min_length=min_length,
            sample_sequence_length=sample_sequence_length,
        ),
        add=add,
        sample=partial(
            sample,
            batch_size=sample_batch_size,
            sequence_length=sample_sequence_length,
            period=period,
        ),
        can_sample=partial(
            can_sample,
            min_length=min_length,
            sample_sequence_length=sample_sequence_length,
        ),
    )
