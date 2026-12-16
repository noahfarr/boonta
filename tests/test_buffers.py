import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from boonta import Trajectory
from boonta.buffers import (
    every_step,
    importance_weights,
    make_blockwise_buffer,
    make_episode_buffer,
    make_prioritised_episode_buffer,
)

ROWS, TIME, LENGTH, BATCH, EPISODE = 2, 32, 4, 256, 5


@struct.dataclass
class Step:
    done: jnp.ndarray
    value: jnp.ndarray


def build(make, get_start_flags=None):
    flags = {} if get_start_flags is None else {"get_start_flags": get_start_flags}
    return make(
        max_size=ROWS * TIME,
        min_length=LENGTH,
        sample_batch_size=BATCH,
        sample_sequence_length=LENGTH,
        add_sequences=True,
        **flags,
    )


def fill(buffer, steps):
    state = buffer.init(
        (
            Step(jnp.ones(ROWS, bool), jnp.zeros(ROWS, jnp.float32)),
            jnp.zeros(ROWS, jnp.int32),
            {},
        )
    )

    def push(state, step):
        pair = jnp.stack([step, step + 1])[:, None]
        trajectory = Trajectory(
            timesteps=Step(
                jnp.broadcast_to(pair % EPISODE == 0, (2, ROWS)),
                jnp.broadcast_to(pair.astype(jnp.float32), (2, ROWS)),
            ),
            actions=jnp.zeros((1, ROWS), jnp.int32),
            aux={},
        )
        return buffer.add(state, trajectory), None

    state, _ = jax.jit(lambda state: jax.lax.scan(push, state, jnp.arange(steps)))(
        state
    )
    return state


BUFFERS = [
    pytest.param(make_episode_buffer, id="episode"),
    pytest.param(make_prioritised_episode_buffer, id="prioritised"),
]


def unpack(sampled):
    return sampled.experience if hasattr(sampled, "experience") else sampled


@pytest.mark.parametrize("make", BUFFERS)
def test_sequences_start_at_episode_starts(make):
    buffer = build(make)
    sampled = unpack(buffer.sample(fill(buffer, 23), jax.random.key(0))).timesteps
    assert np.all(np.asarray(sampled.done)[0])
    np.testing.assert_array_equal(np.asarray(sampled.value)[0] % EPISODE, 0)


@pytest.mark.parametrize("make", BUFFERS)
def test_a_full_buffer_never_wraps_past_the_write_head(make):
    buffer = build(make, every_step)
    values = np.asarray(
        unpack(
            buffer.sample(fill(buffer, TIME + 13), jax.random.key(0))
        ).timesteps.value
    )
    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    assert values.min() >= 13


@pytest.mark.parametrize("make", BUFFERS)
def test_without_episode_starts_any_valid_window_is_drawn_uniformly(make):
    buffer = build(make, lambda experience: jnp.zeros_like(experience[0].done))
    sampled = buffer.sample(fill(buffer, TIME + 13), jax.random.key(0))
    values = np.asarray(unpack(sampled).timesteps.value)

    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    assert values.min() >= 13
    assert len(np.unique(values[0])) > TIME // 2
    if hasattr(sampled, "probabilities"):
        windows = ROWS * (TIME - LENGTH + 1)
        np.testing.assert_allclose(np.asarray(sampled.probabilities), 1 / windows)


def test_every_new_start_gets_the_maximum_priority():
    buffer = build(make_prioritised_episode_buffer, every_step)
    sampled = buffer.sample(fill(buffer, 20), jax.random.key(0))
    starts = np.unique(np.asarray(sampled.experience.timesteps.value)[0])
    np.testing.assert_array_equal(starts, np.arange(20 - LENGTH + 1))


def test_set_priorities_biases_sampling():
    buffer = build(make_prioritised_episode_buffer, every_step)
    state = buffer.set_priorities(fill(buffer, 20), jnp.array([3]), jnp.array([1000.0]))
    sampled = buffer.sample(state, jax.random.key(0))
    starts = np.asarray(sampled.experience.timesteps.value)[0]
    assert np.mean(starts == 3.0) > 0.5
    np.testing.assert_array_equal(
        np.asarray(sampled.indices) % TIME, starts.astype(int)
    )


def test_importance_weights_are_largest_for_the_rarest_samples():
    weights = np.asarray(importance_weights(jnp.array([0.5, 0.1, 0.01]), size=100))
    assert weights.max() == 1.0
    assert weights[2] > weights[1] > weights[0]


@pytest.mark.parametrize("batch_size", [4, 6])
def test_blockwise_buffer_samples_contiguous_sequences_within_each_row_block(
    batch_size,
):
    rows, time = 4, 16
    buffer = make_blockwise_buffer(
        max_size=rows * time,
        min_length=LENGTH,
        sample_batch_size=batch_size,
        sample_sequence_length=LENGTH,
        period=1,
    )
    state = buffer.init(
        (
            Step(jnp.ones(rows, bool), jnp.zeros(rows, jnp.float32)),
            jnp.zeros(rows, jnp.int32),
            {"row": jnp.zeros(rows, jnp.int32)},
        )
    )

    def push(state, step):
        row = jnp.arange(rows, dtype=jnp.int32)
        pair = jnp.stack([step, step + 1])[:, None]
        values = (row[None, :] * 1000 + pair).astype(jnp.float32)
        trajectory = Trajectory(
            timesteps=Step(jnp.zeros((2, rows), bool), values),
            actions=(row * 1000 + step)[None, :],
            aux={"row": row[None, :]},
        )
        return buffer.add(state, trajectory), None

    state, _ = jax.jit(lambda state: jax.lax.scan(push, state, jnp.arange(time)))(state)
    sampled = buffer.sample(state, jax.random.key(0))

    values = np.asarray(sampled.timesteps.value)
    actions = np.asarray(sampled.actions)
    sampled_rows = np.asarray(sampled.aux["row"])
    assert values.shape == (LENGTH, batch_size)
    assert actions.shape == (LENGTH - 1, batch_size)
    assert sampled_rows.shape == (LENGTH - 1, batch_size)
    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    np.testing.assert_array_equal(actions, values[:-1].astype(np.int32))

    blocks = math.gcd(batch_size, rows)
    rows_per_block = rows // blocks
    grouped = sampled_rows[0].reshape(blocks, batch_size // blocks)
    for block in range(blocks):
        low, high = block * rows_per_block, (block + 1) * rows_per_block
        assert np.all((grouped[block] >= low) & (grouped[block] < high))
