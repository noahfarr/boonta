import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from boonta.curricula import usr
from boonta.curricula.usr import USR
from boonta.environments.wrappers import ArchiveAutoReset, RecordEpisodeStatistics
from boonta.podracers import anakin
from boonta.utils import mesh
from dummies import Lasting
from hangar import recipes
from test_archive_auto_reset import archive
from test_plr import ppo
from test_recipes import SMALL, configure, shrink


def test_every_filled_bin_is_equally_likely_and_its_states_share_it():
    times = jnp.array([0, 0, 0, 4, 7, -1])
    slots = USR(archive(num_envs=4), k=4.0, num_bins=4).select(jax.random.key(0), times)
    assert slots.shape == (4,) and int(slots[-1]) == -1
    draws = jax.vmap(lambda key: USR(archive(num_envs=4), 4.0, 4).select(key, times)[:3])(
        jax.random.split(jax.random.key(1), 3000)
    )
    frequencies = np.bincount(np.asarray(draws).ravel(), minlength=6) / draws.size
    np.testing.assert_allclose(frequencies, [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3, 0], atol=0.02)


def test_an_empty_archive_places_no_env():
    slots = USR(archive(num_envs=4), 4.0, 4).select(jax.random.key(0), jnp.full(6, -1))
    np.testing.assert_array_equal(slots, -1)


def replay(make, k=2.0, num_updates=6, **kwargs):
    algorithm, environment, pit, lap = make(
        ppo(), ArchiveAutoReset(Lasting(), 8, capacity=32, stride=2), k=k, num_bins=4, **kwargs
    )
    environment = RecordEpisodeStatistics(environment)
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(anakin.AnakinConfig(rollout_length=4), algorithm, environment, pit, lap)
    state = podracer.init(jax.random.key(0))
    return podracer.train(state, jax.random.key(1), num_updates)


def assert_placed_and_restored(state, logs, num_placed=4):
    held = state.environment_state.env_state
    np.testing.assert_array_equal(np.asarray(held.env_state.clock, np.int32), held.time)
    np.testing.assert_array_equal(np.asarray(state.timestep.obs[:, 0], np.int32), held.time)
    np.testing.assert_array_equal(held.restarted, np.arange(8) < num_placed)
    assert (np.asarray(held.upcoming_slots)[:num_placed] >= 0).all()
    assert np.isfinite(np.asarray(logs["episode_statistics/rho_return"])).any()


def test_usr_places_its_share_of_envs_at_every_rollout():
    assert_placed_and_restored(*replay(usr.make))


def test_a_restart_share_of_one_is_plain_training():
    state, logs = replay(usr.make, k=1.0)
    assert not np.asarray(state.environment_state.env_state.restarted).any()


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
    assert int(np.asarray(state.environment_state.env_state.restarted).sum()) == 16
    podracer.close(state)
