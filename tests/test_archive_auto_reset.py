import jax
import jax.numpy as jnp
import numpy as np

from boonta.environments.wrappers import ArchiveAutoReset
from dummies import Lasting


def archive(num_envs=4, capacity=16, stride=1):
    return ArchiveAutoReset(Lasting(), num_envs, capacity, stride)


def play(environment, num_steps, state=None):
    if state is None:
        state, timestep = environment.init(jax.random.key(0))
    action = jnp.zeros(environment.num_envs, jnp.int32)
    for step in range(num_steps):
        state, timestep = environment.step(jax.random.key(step), state, action)
    return state, timestep


def test_finished_episodes_restart_from_the_start_distribution():
    state, timestep = play(archive(), 6)
    np.testing.assert_array_equal(timestep.terminated, True)
    np.testing.assert_array_equal(state.env_state.clock, 0.0)
    np.testing.assert_array_equal(timestep.info["depth"], 0)
    np.testing.assert_array_equal(timestep.obs[:, 0], 0.0)


def test_each_stored_state_carries_its_observation_and_the_step_its_episode_was_at():
    state, timestep = play(archive(), 9)
    filled = np.asarray(state.depths) >= 0
    assert filled.all()
    depths = np.asarray(state.depths)[filled]
    np.testing.assert_array_equal(np.asarray(state.env_states.clock)[filled], depths)
    np.testing.assert_array_equal(np.asarray(state.observations)[filled, 0], depths)
    np.testing.assert_array_equal(timestep.info["depth"], np.asarray(state.env_state.clock, np.int32))


def test_the_stride_staggers_writes_across_envs():
    state, _ = play(archive(stride=2), 1)
    assert int(state.cursor) == 4
    np.testing.assert_array_equal(np.sort(np.asarray(state.depths)[:4]), [0, 0, 1, 1])


def test_a_slot_cuts_its_env_into_the_stored_state_at_the_next_step():
    environment = archive()
    state, _ = play(environment, 3)
    state = state.replace(
        depths=state.depths.at[5].set(4),
        env_states=state.env_states.replace(clock=state.env_states.clock.at[5].set(4.0)),
        observations=state.observations.at[5, 0].set(4.0),
    )
    state = environment.update(state, jax.random.key(0), slots=jnp.array([5, -1, -1, -1]))
    state, timestep = play(environment, 1, state)
    np.testing.assert_array_equal(state.env_state.clock, [4.0, 4.0, 4.0, 4.0])
    np.testing.assert_array_equal(timestep.truncated, [True, False, False, False])
    np.testing.assert_array_equal(timestep.info["depth"], [4, 4, 4, 4])
    np.testing.assert_array_equal(state.placed, [True, False, False, False])
    np.testing.assert_array_equal(state.pending, -1)
    state, timestep = play(environment, 1, state)
    np.testing.assert_array_equal(state.env_state.clock, [5.0, 5.0, 5.0, 5.0])


def test_an_empty_slot_is_never_restored():
    environment = archive(capacity=64)
    state, _ = play(environment, 1)
    state = environment.update(state, jax.random.key(0), slots=jnp.full(4, 63))
    state, timestep = play(environment, 1, state)
    np.testing.assert_array_equal(state.env_state.clock, 2.0)
    np.testing.assert_array_equal(timestep.truncated, False)
