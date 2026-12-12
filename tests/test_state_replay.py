import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from boonta.curricula import state_replay
from boonta.curricula.state_replay import (Ledger, StateReplay, depth_bins,
                                           proportional, uniform,
                                           water_filling)
from boonta.environments.wrappers import (RecordEpisodeStatistics,
                                          SameStepAutoReset, StateBuffer)
from boonta.podracers import anakin
from boonta.utils import mesh
from dummies import Dial
from hangar import recipes
from test_plr import ppo
from test_recipes import SMALL, configure, shrink

FILLED = jnp.array([True, True, False, True])
WORTH = jnp.array([4.0, 1.0, 9.0, 1.0])


def test_uniform_spreads_over_the_filled_bins():
    np.testing.assert_allclose(uniform(WORTH, jnp.zeros(4), 3.0, FILLED), [1 / 3, 1 / 3, 0, 1 / 3])


def test_proportional_follows_the_worth_of_the_filled_bins():
    np.testing.assert_allclose(proportional(WORTH, jnp.zeros(4), 3.0, FILLED), [4 / 6, 1 / 6, 0, 1 / 6])


def test_water_filling_with_nothing_committed_follows_the_square_root_of_worth():
    np.testing.assert_allclose(
        water_filling(WORTH, jnp.zeros(4), 3.0, FILLED), [0.5, 0.25, 0, 0.25], atol=1e-5
    )


def test_water_filling_skips_a_bin_the_start_distribution_already_fills():
    committed = jnp.array([3.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        water_filling(WORTH, committed, 3.0, FILLED), [0, 0.5, 0, 0.5], atol=1e-5
    )


def test_allocations_fall_back_to_uniform_without_worth():
    for allocate in (proportional, water_filling):
        np.testing.assert_allclose(
            allocate(jnp.zeros(4), jnp.zeros(4), 3.0, FILLED), [1 / 3, 1 / 3, 0, 1 / 3]
        )


def test_depth_bins_split_the_span_into_equal_widths():
    np.testing.assert_array_equal(depth_bins(jnp.arange(8), 8, 4), [0, 0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(depth_bins(jnp.array([9, 12]), 8, 4), [3, 3])


class Lasting(Dial):
    def step(self, key, state, action):
        state, timestep = super().step(key, state, action)
        return state, timestep.replace(terminated=state.clock >= 6.0)


def buffer(num_envs=4, capacity=16, stride=1, num_restored=2):
    return StateBuffer(SameStepAutoReset(Lasting(), num_envs), capacity, stride, num_restored)


def play(environment, num_steps):
    state, timestep = environment.init(jax.random.key(0))
    action = jnp.zeros(environment.num_envs, jnp.int32)
    for step in range(num_steps):
        state, timestep = environment.step(jax.random.key(step), state, action)
    return state, timestep


def test_each_stored_state_carries_the_step_its_episode_was_at():
    state, timestep = play(buffer(), 9)
    filled = np.asarray(state.depths) >= 0
    assert filled.all()
    np.testing.assert_array_equal(np.asarray(state.snapshots.clock)[filled], np.asarray(state.depths)[filled])
    np.testing.assert_array_equal(np.asarray(state.observations)[filled, 0], np.asarray(state.depths)[filled])
    np.testing.assert_array_equal(timestep.info["depth"], np.asarray(state.env_state.clock, np.int32))


def test_the_stride_staggers_writes_across_envs():
    state, _ = play(buffer(stride=2), 1)
    assert int(state.cursor) == 4
    np.testing.assert_array_equal(np.sort(np.asarray(state.depths)[:4]), [0, 0, 1, 1])


def test_restoring_moves_only_the_restored_envs_to_the_stored_state():
    environment = buffer()
    state, timestep = play(environment, 3)
    state = state.replace(depths=state.depths.at[5].set(4), snapshots=state.snapshots.replace(
        clock=state.snapshots.clock.at[5].set(4.0)))
    restored_state, obs = environment.restore(state, jnp.array([5, -1]), timestep.obs)
    np.testing.assert_array_equal(restored_state.env_state.clock, [4.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(restored_state.depth, [4, 3, 3, 3])
    np.testing.assert_array_equal(obs[:, 0], [state.observations[5, 0], 3.0, 3.0, 3.0])


def test_an_empty_slot_is_never_restored():
    environment = buffer(capacity=64)
    state, timestep = play(environment, 1)
    restored_state, obs = environment.restore(state, jnp.array([63, 63]), timestep.obs)
    np.testing.assert_array_equal(restored_state.env_state.clock, state.env_state.clock)
    np.testing.assert_array_equal(obs, timestep.obs)


def pit(allocate=uniform, num_restored=2):
    return StateReplay(
        buffer(num_restored=num_restored),
        num_bins=4,
        max_depth=8,
        rate=0.5,
        floor=0.0,
        gamma=0.99,
        gae_lambda=0.95,
        allocate=allocate,
    )


def test_uniform_replay_weighs_every_filled_bin_equally():
    depths = jnp.array([0, 0, 0, 4, 7, -1])
    zeros = jnp.zeros(8)
    probabilities = pit().probabilities(Ledger(zeros, zeros, zeros), depths)
    np.testing.assert_allclose(probabilities, [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3, 0], rtol=1e-6)


def test_replay_prefers_the_bins_with_more_reach_times_power():
    depths = jnp.array([0, 7])
    ledger = Ledger(
        reach=jnp.array([1.0, 0, 0, 0, 0, 0, 0, 1.0]),
        visits=jnp.ones(8),
        power=jnp.array([1.0, 0, 0, 0, 0, 0, 0, 3.0]),
    )
    np.testing.assert_allclose(pit(proportional).probabilities(ledger, depths), [0.25, 0.75], rtol=1e-6)


def train(allocate, k=2.0, num_updates=6):
    algorithm, environment, replay, lap = state_replay.make(
        ppo(),
        SameStepAutoReset(Lasting(), 8),
        k=k,
        capacity=32,
        stride=2,
        num_bins=4,
        max_depth=16,
        rate=0.1,
        floor=0.1,
        gamma=0.99,
        gae_lambda=0.95,
        allocate=allocate,
    )
    environment = RecordEpisodeStatistics(environment)
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(anakin.AnakinConfig(rollout_length=4), algorithm, environment, replay, lap)
    state = podracer.init(jax.random.key(0))
    return podracer, *podracer.train(state, jax.random.key(1), num_updates)


def test_replay_restores_the_restored_envs_at_every_rollout():
    for allocate in (uniform, proportional, water_filling):
        podracer, state, logs = train(allocate)
        held = state.environment_state.env_state
        np.testing.assert_array_equal(state.timestep.info["depth"], held.depth)
        np.testing.assert_array_equal(np.asarray(held.env_state.clock, np.int32), held.depth)
        np.testing.assert_array_equal(np.asarray(state.timestep.obs[:, 0], np.int32), held.depth)
        assert np.isfinite(np.asarray(logs["replay/restore_depth"])).all()
        assert np.isfinite(np.asarray(logs["episode_statistics/rho_return"])).any()
        assert float(state.pit_state.reach.sum()) > 0


def test_a_restart_share_of_one_is_plain_training():
    podracer, state, logs = train(uniform, k=1.0)
    assert "replay/restore_depth" not in logs
    assert float(state.pit_state.reach.sum()) == float(state.pit_state.visits.sum())


@pytest.mark.parametrize("curriculum", ["usr", "psr"])
@pytest.mark.parametrize("environment", ["gymnax/minatar/breakout", "dune_sea/chain_of_forks"])
def test_the_minatar_and_forks_recipes_serve_both_replays(environment, curriculum):
    cfg = shrink(configure("ppo", environment, *SMALL, f"curriculum={curriculum}", "curriculum.k=2.0"))
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))
    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 2)
    assert podracer.pit.environment.num_restored == 16
    assert np.isfinite(np.asarray(logs["replay/restore_depth"])).all()
    podracer.close(state)
