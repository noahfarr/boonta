import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from boonta.curricula import usr
from boonta.curricula.usr import USR, depth_bins
from boonta.environments.wrappers import RecordEpisodeStatistics, SameStepAutoReset
from boonta.podracers import anakin
from boonta.utils import mesh
from dummies import Lasting
from hangar import recipes
from test_plr import ppo
from test_recipes import SMALL, configure, shrink
from test_state_buffer import buffer


def test_depth_bins_split_the_span_into_equal_widths():
    np.testing.assert_array_equal(depth_bins(jnp.arange(8), 8, 4), [0, 0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(depth_bins(jnp.array([9, 12]), 8, 4), [3, 3])


def test_every_filled_bin_is_equally_likely_and_its_states_share_it():
    probabilities = USR(buffer(), num_bins=4).probabilities(jnp.array([0, 0, 0, 4, 7, -1]))
    np.testing.assert_allclose(probabilities, [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3, 0], rtol=1e-6)


def replay(make, k=2.0, num_updates=6, **kwargs):
    algorithm, environment, pit, lap = make(
        ppo(), SameStepAutoReset(Lasting(), 8), k=k, capacity=32, stride=2, num_bins=4, **kwargs
    )
    environment = RecordEpisodeStatistics(environment)
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(anakin.AnakinConfig(rollout_length=4), algorithm, environment, pit, lap)
    state = podracer.init(jax.random.key(0))
    return podracer.train(state, jax.random.key(1), num_updates)


def assert_restored_at_their_depths(state, logs):
    held = state.environment_state.env_state
    np.testing.assert_array_equal(state.timestep.info["depth"], held.depth)
    np.testing.assert_array_equal(np.asarray(held.env_state.clock, np.int32), held.depth)
    np.testing.assert_array_equal(np.asarray(state.timestep.obs[:, 0], np.int32), held.depth)
    assert np.isfinite(np.asarray(logs["replay/restore_depth"])).all()
    assert np.isfinite(np.asarray(logs["episode_statistics/rho_return"])).any()


def test_usr_restores_the_restored_envs_at_every_rollout():
    assert_restored_at_their_depths(*replay(usr.make))


def test_a_restart_share_of_one_is_plain_training():
    state, logs = replay(usr.make, k=1.0)
    assert "replay/restore_depth" not in logs
    assert np.isfinite(np.asarray(logs["episode_statistics/rho_return"])).any()


@pytest.mark.parametrize(
    "environment",
    ["gymnax/minatar/breakout", "dune_sea/chain_of_forks", "jumanji/pac_man", "jumanji/game_2048"],
)
@pytest.mark.parametrize("curriculum", ["usr", "psr"])
def test_the_replay_recipes_serve_usr_and_psr(environment, curriculum):
    cfg = shrink(configure("ppo", environment, *SMALL, f"curriculum={curriculum}", "curriculum.k=2.0"))
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))
    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 2)
    assert podracer.pit.environment.num_restored == 16
    assert np.isfinite(np.asarray(logs["replay/restore_depth"])).all()
    podracer.close(state)
