import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Trajectory
from boonta.buffer import Buffer, importance_weights

ROWS, TIME, LENGTH, BATCH = 2, 32, 3, 256


@struct.dataclass
class Step:
    done: jnp.ndarray
    value: jnp.ndarray


def build(weight_exponent=None):
    return Buffer(
        max_size=ROWS * TIME,
        batch_size=BATCH,
        sequence_length=LENGTH,
        min_size=LENGTH,
        weight_exponent=weight_exponent,
    )


def fill(buffer, steps, rows=ROWS, rollout_length=1):
    state = buffer.init(
        Step(jnp.ones((rows,), bool), jnp.zeros((rows,), jnp.float32)),
        jnp.zeros((rows,), jnp.int32),
        {"row": jnp.zeros((rows,), jnp.int32)},
    )
    row_ids = jnp.arange(rows, dtype=jnp.int32)
    num_chunks = steps // rollout_length

    def push(state, chunk):
        base = chunk * rollout_length
        t_steps = base + jnp.arange(rollout_length + 1, dtype=jnp.int32)
        a_steps = base + jnp.arange(rollout_length, dtype=jnp.int32)
        timesteps = Step(
            done=jnp.zeros((rollout_length + 1, rows), dtype=bool),
            value=jnp.broadcast_to(
                t_steps[:, None].astype(jnp.float32), (rollout_length + 1, rows)
            ),
        )
        trajectory = Trajectory(
            timesteps=timesteps,
            actions=jnp.broadcast_to(a_steps[:, None], (rollout_length, rows)),
            aux={"row": jnp.broadcast_to(row_ids[None, :], (rollout_length, rows))},
        )
        return buffer.add(state, trajectory), None

    state, _ = jax.jit(lambda s: jax.lax.scan(push, s, jnp.arange(num_chunks)))(state)
    return state


EXPONENTS = [
    pytest.param(None, id="uniform"),
    pytest.param(0.6, id="weighted"),
]


@pytest.mark.parametrize("weight_exponent", EXPONENTS)
@pytest.mark.parametrize("rollout_length", [1, 4])
def test_a_full_buffer_never_wraps_past_the_write_head(weight_exponent, rollout_length):
    buffer = build(weight_exponent)
    steps = ((TIME + 13) // rollout_length) * rollout_length
    state = fill(buffer, steps, rollout_length=rollout_length)
    sampled = buffer.sample(state, jax.random.key(0))
    values = np.asarray(sampled.trajectory.timesteps.value)
    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    assert values.min() >= steps - (TIME - 1)
    assert values.max() <= steps
    if weight_exponent is not None:
        windows = ROWS * (TIME - 1 - LENGTH + 1)
        np.testing.assert_allclose(np.asarray(sampled.probabilities), 1 / windows)


def test_storage_is_zero_initialized_and_unweighted_allocates_no_weights():
    uniform = Buffer(max_size=64, batch_size=8, sequence_length=1)
    uniform_state = uniform.init(
        Step(jnp.ones((4,), bool), jnp.ones((4,), jnp.float32)),
        jnp.ones((4,), jnp.int32),
    )
    assert uniform_state.weights is None
    for leaf in jax.tree.leaves((uniform_state.timesteps, uniform_state.actions)):
        np.testing.assert_array_equal(np.asarray(leaf), 0)

    weighted = Buffer(max_size=64, batch_size=8, sequence_length=1, weight_exponent=0.6)
    weighted_state = weighted.init(
        Step(jnp.ones((4,), bool), jnp.ones((4,), jnp.float32)),
        jnp.ones((4,), jnp.int32),
    )
    for leaf in jax.tree.leaves(
        (
            weighted_state.timesteps,
            weighted_state.actions,
            weighted_state.weights.values,
            weighted_state.weights.block_sums,
        )
    ):
        np.testing.assert_array_equal(np.asarray(leaf), 0)
    assert float(weighted_state.weights.max_value) == 1.0


def test_every_new_start_gets_the_maximum_weight():
    buffer = build(0.6)
    sampled = buffer.sample(fill(buffer, 20), jax.random.key(0))
    starts = np.unique(np.asarray(sampled.trajectory.timesteps.value)[0])
    np.testing.assert_array_equal(starts, np.arange(20 - LENGTH + 1))


def test_set_weights_biases_sampling_and_matches_distribution():
    buffer = Buffer(
        max_size=ROWS * TIME,
        batch_size=4096,
        sequence_length=1,
        min_size=1,
        weight_exponent=1.0,
    )
    state = fill(buffer, 10)
    state = buffer.set_weights(state, jnp.array([3]), jnp.array([100.0]))
    sampled = buffer.sample(state, jax.random.key(0))
    starts = np.asarray(sampled.trajectory.timesteps.value)[0]
    rows = np.asarray(sampled.trajectory.aux["row"])[0]
    row0_starts = starts[rows == 0]
    expected = 100.0 / (100.0 + (10 - 1))
    assert abs(np.mean(row0_starts == 3.0) - expected) < 0.03
    np.testing.assert_array_equal(
        np.asarray(sampled.indices) % TIME, starts.astype(int)
    )


@pytest.mark.parametrize("sequence_length,rollout_length", [(1, 1), (3, 4)])
def test_weighted_buffer_has_zero_drift_and_never_samples_unwritten_slots(
    sequence_length, rollout_length
):
    rows, time, batch_size = 16, 128, 64
    buffer = Buffer(
        max_size=rows * time,
        batch_size=batch_size,
        sequence_length=sequence_length,
        min_size=1,
        weight_exponent=0.6,
    )
    state = fill(buffer, 12, rows=rows, rollout_length=rollout_length)

    def stress(state, step_key):
        sample_key, weight_key = jax.random.split(step_key)
        batch = buffer.sample(state, sample_key)
        raw = jnp.where(
            jax.random.bernoulli(weight_key, 0.5, (batch_size,)),
            jax.random.uniform(weight_key, (batch_size,), minval=1e-4, maxval=1e3),
            0.0,
        )
        state = buffer.set_weights(state, batch.indices, raw)
        return state, (
            batch.indices,
            batch.trajectory.timesteps.value,
            batch.probabilities,
        )

    keys = jax.random.split(jax.random.key(42), 500)
    state, (all_indices, all_values, all_probs) = jax.jit(
        lambda s: jax.lax.scan(stress, s, keys)
    )(state)

    cols = np.asarray(all_indices) % time
    assert cols.max() <= 12 - sequence_length
    np.testing.assert_array_equal(np.diff(np.asarray(all_values), axis=1), 1.0)
    assert np.isfinite(np.asarray(all_probs)).all()
    assert (np.asarray(all_probs) > 0.0).all()

    valid_weights = np.asarray(state.weights.values)[:, : 12 - sequence_length + 1]
    np.testing.assert_allclose(
        np.asarray(state.weights.block_sums).sum(axis=-1),
        valid_weights.sum(axis=-1),
        rtol=1e-5,
        atol=1e-4,
    )

    t_steps = jnp.arange(rollout_length + 1, dtype=jnp.int32)
    a_steps = jnp.arange(rollout_length, dtype=jnp.int32)
    row_ids = jnp.arange(rows, dtype=jnp.int32)

    def push_wrap(state, step_idx):
        base = 12 + step_idx * rollout_length
        traj = Trajectory(
            timesteps=Step(
                done=jnp.zeros((rollout_length + 1, rows), bool),
                value=jnp.broadcast_to(
                    (base + t_steps)[:, None].astype(jnp.float32),
                    (rollout_length + 1, rows),
                ),
            ),
            actions=jnp.broadcast_to((base + a_steps)[:, None], (rollout_length, rows)),
            aux={"row": jnp.broadcast_to(row_ids[None, :], (rollout_length, rows))},
        )
        return buffer.add(state, traj), None

    state, _ = jax.jit(lambda s: jax.lax.scan(push_wrap, s, jnp.arange(45)))(state)
    positions = np.arange(time)
    age = (int(state.index) - 1 - positions) % time
    valid_mask = (age >= sequence_length - 1) & (age < int(state.size))
    expected_row_sums = np.where(
        valid_mask[None, :], np.asarray(state.weights.values), 0.0
    ).sum(axis=-1)
    np.testing.assert_allclose(
        np.asarray(state.weights.block_sums).sum(axis=-1),
        expected_row_sums,
        rtol=1e-5,
        atol=1e-4,
    )


def test_weighted_buffer_falls_back_cleanly_when_empty_or_all_zero():
    buffer = Buffer(max_size=64, batch_size=8, sequence_length=2, weight_exponent=0.6)
    empty = buffer.init(
        Step(jnp.ones((4,), bool), jnp.zeros((4,), jnp.float32)),
        jnp.zeros((4,), jnp.int32),
    )
    assert not bool(buffer.can_sample(empty))
    sampled_empty = buffer.sample(empty, jax.random.key(0))
    assert np.isfinite(np.asarray(sampled_empty.probabilities)).all()

    filled = fill(buffer, 5, rows=4)
    all_idx = jnp.arange(4 * 16, dtype=jnp.int32)
    zeroed = buffer.set_weights(filled, all_idx, jnp.zeros_like(all_idx, jnp.float32))
    sampled_zero = buffer.sample(zeroed, jax.random.key(1))
    values = np.asarray(sampled_zero.trajectory.timesteps.value)
    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    assert np.isfinite(np.asarray(sampled_zero.probabilities)).all()
    assert (np.asarray(sampled_zero.probabilities) > 0.0).all()


def test_clear_empties_a_buffer_and_respects_population_masks():
    buffer = Buffer(max_size=64, batch_size=8, sequence_length=1, weight_exponent=0.6)
    s0 = fill(buffer, 6, rows=4)
    s1 = buffer.set_weights(fill(buffer, 8, rows=4), jnp.array([2]), jnp.array([50.0]))

    emptied = buffer.clear(s1)
    assert int(emptied.index) == 0
    assert int(emptied.size) == 0
    assert float(emptied.weights.max_value) == 1.0
    assert float(emptied.weights.values.max()) == 0.0
    assert float(emptied.weights.block_sums.max()) == 0.0

    stacked = jax.tree.map(lambda a, b: jnp.stack([a, b]), s0, s1)
    cleared = Buffer.clear(stacked, jnp.array([False, True]))

    assert int(cleared.index[0]) == int(s0.index)
    assert int(cleared.size[0]) == int(s0.size)
    assert int(cleared.index[1]) == 0
    assert int(cleared.size[1]) == 0
    assert float(cleared.weights.max_value[1]) == 1.0
    assert float(cleared.weights.values[1].max()) == 0.0
    assert float(cleared.weights.block_sums[1].max()) == 0.0
    assert float(cleared.weights.values[0].max()) > 0.0


def test_importance_weights_are_largest_for_the_rarest_samples():
    weights = np.asarray(importance_weights(jnp.array([0.5, 0.1, 0.01]), size=100))
    assert weights.max() == 1.0
    assert weights[2] > weights[1] > weights[0]


@pytest.mark.parametrize("weight_exponent", EXPONENTS)
@pytest.mark.parametrize("batch_size", [4, 6])
def test_blockwise_buffer_samples_contiguous_sequences_within_each_row_block(
    weight_exponent, batch_size
):
    rows, time = 4, 16
    buffer = Buffer(
        max_size=rows * time,
        batch_size=batch_size,
        sequence_length=LENGTH,
        min_size=LENGTH,
        weight_exponent=weight_exponent,
    )
    state = buffer.init(
        Step(jnp.zeros((rows,), bool), jnp.zeros((rows,), jnp.float32)),
        jnp.zeros((rows,), jnp.int32),
        {"row": jnp.zeros((rows,), jnp.int32)},
    )
    row = jnp.arange(rows, dtype=jnp.int32)

    def push(state, step):
        value = (row * 1000 + step).astype(jnp.float32)
        next_value = (row * 1000 + step + 1).astype(jnp.float32)
        trajectory = Trajectory(
            timesteps=Step(
                done=jnp.zeros((2, rows), bool),
                value=jnp.stack([value, next_value]),
            ),
            actions=value.astype(jnp.int32)[None, :],
            aux={"row": row[None, :]},
        )
        return buffer.add(state, trajectory), None

    state, _ = jax.jit(lambda s: jax.lax.scan(push, s, jnp.arange(time - 1)))(state)
    sampled = buffer.sample(state, jax.random.key(0))

    values = np.asarray(sampled.trajectory.timesteps.value)
    actions = np.asarray(sampled.trajectory.actions)
    sampled_rows = np.asarray(sampled.trajectory.aux["row"])
    assert values.shape == (LENGTH + 1, batch_size)
    assert actions.shape == (LENGTH, batch_size)
    assert sampled_rows.shape == (LENGTH, batch_size)
    np.testing.assert_array_equal(np.diff(values, axis=0), 1.0)
    np.testing.assert_array_equal(actions, values[:-1].astype(np.int32))

    blocks = math.gcd(batch_size, rows)
    rows_per_block = rows // blocks
    grouped = sampled_rows[0].reshape(blocks, batch_size // blocks)
    for block in range(blocks):
        low, high = block * rows_per_block, (block + 1) * rows_per_block
        assert np.all((grouped[block] >= low) & (grouped[block] < high))


@pytest.mark.slow
def test_weighted_buffer_shards_with_its_environments_and_matches_single_device():
    from dummies import corridor
    from flax import linen as nn
    from zoo import adam, encoder, explore, num_actions, online, shards_as, wrap

    from boonta.algorithms import DQN
    from boonta.curricula import per
    from boonta.networks import EpsilonGreedy, Network

    def run(devices: int):
        num_envs = 8
        env = wrap(corridor(), num_envs)
        algo = DQN(
            num_updates=2,
            gamma=0.99,
            tau=0.05,
            network=Network(
                feature_extractor=encoder(),
                head=EpsilonGreedy(nn.Dense(num_actions(corridor()))),
            ),
            exploration_schedule=explore(num_envs * 100),
            buffer=Buffer(
                max_size=4096,
                batch_size=64,
                sequence_length=1,
                weight_exponent=0.6,
            ),
            optimizer=adam(1e-3),
        )
        algo, env, _ = per.make(algo, env)
        podracer = online(algo, env, num_envs, 1, devices=devices)
        state = podracer.init(jax.random.key(0))
        state, _ = podracer.train(state, jax.random.key(1), 12 * podracer.batch_size)
        return podracer, state

    _, single = run(1)
    podracer, sharded = run(4)

    buf = sharded.algorithm_state.buffer_state
    for leaf in jax.tree.leaves(
        (buf.timesteps, buf.actions, buf.weights.values, buf.weights.block_sums)
    ):
        assert shards_as(leaf, P("data"))
    _, time = buf.weights.values.shape

    collective = re.compile(r"(all-gather|all-reduce|collective-permute|all-to-all)\(")
    shape = re.compile(r"\[([0-9,]*)\]")
    text = (
        type(podracer)
        .train.lower(podracer, sharded, jax.random.key(1), 4 * podracer.batch_size)
        .compile()
        .as_text()
    )
    moved = [
        dimensions.split(",")
        for line in text.splitlines()
        if (match := collective.search(line))
        for dimensions in shape.findall(line[: match.start()].split("=", 1)[-1])
    ]
    assert moved, "devices should exchange gradients"
    assert not [dimensions for dimensions in moved if str(time) in dimensions]

    for a, b in zip(
        jax.tree.leaves(single.algorithm_state.params),
        jax.tree.leaves(sharded.algorithm_state.params),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(single.algorithm_state.buffer_state.weights.values),
        np.asarray(sharded.algorithm_state.buffer_state.weights.values),
        atol=1e-5,
        rtol=1e-5,
    )
