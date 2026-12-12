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
    np.testing.assert_array_equal(timestep.info["time"], 0)
    np.testing.assert_array_equal(timestep.obs[:, 0], 0.0)


def test_each_stored_state_carries_its_observation_and_the_step_its_episode_was_at():
    state, timestep = play(archive(), 9)
    filled = np.asarray(state.times) >= 0
    assert filled.all()
    times = np.asarray(state.times)[filled]
    np.testing.assert_array_equal(np.asarray(state.env_states.clock)[filled], times)
    np.testing.assert_array_equal(np.asarray(state.observations)[filled, 0], times)
    np.testing.assert_array_equal(timestep.info["time"], np.asarray(state.env_state.clock, np.int32))


def test_the_stride_staggers_writes_across_envs():
    state, _ = play(archive(stride=2), 1)
    assert int(state.cursor) == 4
    np.testing.assert_array_equal(np.sort(np.asarray(state.times)[:4]), [0, 0, 1, 1])


def one_hot(slot, capacity=16):
    return jnp.zeros(capacity).at[slot].set(1.0)


def test_restarted_envs_are_cut_into_a_drawn_state_and_return_to_it_when_their_episode_ends():
    environment = archive(capacity=64)
    state, _ = play(environment, 3)
    state = state.replace(
        times=state.times.at[5].set(4),
        env_states=state.env_states.replace(clock=state.env_states.clock.at[5].set(4.0)),
        observations=state.observations.at[5, 0].set(4.0),
    )
    rho_mask = jnp.array([False, True, True, True])
    state = environment.update(state, jax.random.key(0), weights=one_hot(5, 64), rho_mask=rho_mask)
    state, timestep = play(environment, 1, state)
    np.testing.assert_array_equal(state.env_state.clock, [4.0, 4.0, 4.0, 4.0])
    np.testing.assert_array_equal(timestep.truncated, [True, False, False, False])
    np.testing.assert_array_equal(timestep.info["slot"], [5, -1, -1, -1])
    state, timestep = play(environment, 2, state)
    np.testing.assert_array_equal(timestep.terminated, [True, True, True, True])
    np.testing.assert_array_equal(timestep.info["time"], [4, 0, 0, 0])
    np.testing.assert_array_equal(timestep.info["slot"], [5, -1, -1, -1])


def test_an_empty_slot_is_never_restored():
    environment = archive(capacity=64)
    state, _ = play(environment, 1)
    state = environment.update(state, jax.random.key(0), weights=one_hot(63, 64), rho_mask=jnp.zeros(4, bool))
    state, timestep = play(environment, 1, state)
    np.testing.assert_array_equal(state.env_state.clock, 2.0)
    np.testing.assert_array_equal(timestep.truncated, False)
