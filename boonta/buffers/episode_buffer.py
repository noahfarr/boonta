from collections.abc import Callable

import jax
import jax.numpy as jnp
from flashbax import utils
from flashbax.buffers.trajectory_buffer import (
    Experience,
    TrajectoryBuffer,
    TrajectoryBufferState,
    make_trajectory_buffer,
)
from jax.experimental.layout import Layout, with_layout_constraint

from boonta import Trajectory
from boonta.utils import Array, Key


def episode_starts(experience: Experience) -> Array:
    timesteps, *_ = experience
    return timesteps.done


def every_step(experience: Experience) -> Array:
    timesteps, *_ = experience
    return jnp.ones_like(timesteps.done)


def validate(
    max_size: int,
    min_length: int,
    sample_sequence_length: int,
    add_batch_size: int,
) -> None:
    time = max_size // add_batch_size
    assert time >= 2, (
        f"Each row needs at least 2 steps, but max_size // add_batch_size is "
        f"{max_size} // {add_batch_size} = {time}."
    )
    assert min_length // add_batch_size <= time, (
        f"Expected min_length ({min_length}) to fit in rows of {time} steps."
    )
    assert sample_sequence_length <= time, (
        f"Expected sample_sequence_length ({sample_sequence_length}) to fit in "
        f"rows of {time} steps."
    )


def startable(state: TrajectoryBufferState, sample_sequence_length: int) -> Array:
    _, time = utils.get_tree_shape_prefix(state.experience, n_axes=2)
    positions = jnp.arange(time)
    filled = positions + sample_sequence_length <= state.current_index
    wrapped = (positions - state.current_index) % time <= time - sample_sequence_length
    return jnp.where(state.is_full, wrapped, filled)


def candidates(flags: Array, valid: Array) -> Array:
    flagged = flags.astype(bool) & valid
    windows = jnp.where(flagged.any(), flagged, valid)
    return jnp.where(windows.any(), windows, True).reshape(-1).astype(jnp.float32)


def window(
    experience: Experience, rows: Array, starts: Array, sample_sequence_length: int
) -> Experience:
    def gather(leaf):
        size, time, *rest = leaf.shape
        positions = (starts[:, None] + jnp.arange(sample_sequence_length)) % time
        flat = leaf.reshape(size * time, *rest)
        return jnp.take(flat, rows[:, None] * time + positions, axis=0)

    return jax.tree.map(gather, experience)


def unpack(trajectory: Trajectory, add_batches: bool) -> Experience:
    steps = (
        jax.tree.map(lambda leaf: leaf[:-1], trajectory.timesteps),
        trajectory.actions,
        trajectory.aux,
    )
    if add_batches:
        return jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), steps)
    return jax.tree.map(lambda leaf: leaf[None], steps)


def pack(experience: Experience) -> Trajectory:
    timesteps, actions, aux = jax.tree.map(
        lambda leaf: jnp.swapaxes(leaf, 0, 1), experience
    )
    return Trajectory(
        timesteps=timesteps,
        actions=jax.tree.map(lambda leaf: leaf[:-1], actions),
        aux=jax.tree.map(lambda leaf: leaf[:-1], aux),
    )


def make_episode_buffer(
    max_size: int,
    min_length: int,
    sample_batch_size: int,
    sample_sequence_length: int,
    get_start_flags: Callable[[Experience], Array] = episode_starts,
    add_sequences: bool = False,
    add_batch_size: int | None = None,
) -> TrajectoryBuffer:
    del add_sequences
    add_batches = add_batch_size is not None
    rows = add_batch_size or 1
    validate(max_size, min_length, sample_sequence_length, rows)

    buffer = make_trajectory_buffer(
        max_length_time_axis=max_size // rows,
        min_length_time_axis=max(min_length // rows, sample_sequence_length),
        add_batch_size=rows,
        sample_batch_size=sample_batch_size,
        sample_sequence_length=sample_sequence_length,
        period=1,
        max_size=None,
    )

    def add(
        state: TrajectoryBufferState, trajectory: Trajectory
    ) -> TrajectoryBufferState:
        state = buffer.add(state, unpack(trajectory, add_batches))
        return state.replace(
            experience=jax.tree.map(
                lambda leaf: with_layout_constraint(
                    leaf, Layout(tuple(range(leaf.ndim)))
                ),
                state.experience,
            )
        )

    def sample(state: TrajectoryBufferState, key: Key) -> Trajectory:
        size, time = utils.get_tree_shape_prefix(state.experience, n_axes=2)
        weights = candidates(
            get_start_flags(state.experience), startable(state, sample_sequence_length)
        )
        flat = jax.random.choice(
            key, size * time, (sample_batch_size,), p=weights / weights.sum()
        )
        return pack(
            window(state.experience, flat // time, flat % time, sample_sequence_length)
        )

    return buffer.replace(add=add, sample=sample)
