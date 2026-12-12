import jax
import jax.numpy as jnp
import numpy as np

from boonta.environments.wrappers import SameStepAutoReset, StateBuffer
from dummies import Lasting


def buffer(num_envs=4, capacity=16, stride=1, num_restored=2):
    return StateBuffer(SameStepAutoReset(Lasting(), num_envs), capacity, stride, num_restored)


def play(environment, num_steps):
    state, timestep = environment.init(jax.random.key(0))
    action = jnp.zeros(environment.num_envs, jnp.int32)
    for step in range(num_steps):
        state, timestep = environment.step(jax.random.key(step), state, action)
    return state, timestep


def test_each_stored_state_carries_its_observation_and_the_step_its_episode_was_at():
    state, timestep = play(buffer(), 9)
    filled = np.asarray(state.depths) >= 0
    assert filled.all()
    depths = np.asarray(state.depths)[filled]
    np.testing.assert_array_equal(np.asarray(state.snapshots.clock)[filled], depths)
    np.testing.assert_array_equal(np.asarray(state.observations)[filled, 0], depths)
    np.testing.assert_array_equal(timestep.info["depth"], np.asarray(state.env_state.clock, np.int32))


def test_the_stride_staggers_writes_across_envs():
    state, _ = play(buffer(stride=2), 1)
    assert int(state.cursor) == 4
    np.testing.assert_array_equal(np.sort(np.asarray(state.depths)[:4]), [0, 0, 1, 1])


def test_restoring_moves_only_the_restored_envs_to_the_stored_state():
    environment = buffer()
    state, timestep = play(environment, 3)
    state = state.replace(
        depths=state.depths.at[5].set(4),
        snapshots=state.snapshots.replace(clock=state.snapshots.clock.at[5].set(4.0)),
    )
    restored, obs = environment.restore(state, jnp.array([5, -1]), timestep.obs)
    np.testing.assert_array_equal(restored.env_state.clock, [4.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(restored.depth, [4, 3, 3, 3])
    np.testing.assert_array_equal(obs[:, 0], [state.observations[5, 0], 3.0, 3.0, 3.0])


def test_an_empty_slot_is_never_restored():
    environment = buffer(capacity=64)
    state, timestep = play(environment, 1)
    restored, obs = environment.restore(state, jnp.array([63, 63]), timestep.obs)
    np.testing.assert_array_equal(restored.env_state.clock, state.env_state.clock)
    np.testing.assert_array_equal(obs, timestep.obs)
