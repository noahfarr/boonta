import operator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import zoo
from dummies import Corridor, Dial
from flax import struct
from hydra.utils import instantiate
from jax.sharding import PartitionSpec as P
from omegaconf import OmegaConf

from boonta import Timestep, Trajectory
from boonta.algorithms.dqn import DQN
from boonta.algorithms.ppo import PPO
from boonta.algorithms.sac import SAC
from boonta.algorithms.wrappers.neural_population import NeuralPopulation, condition
from boonta.artifacts import Checkpoint
from boonta.curricula import league, ler, neupl, per, plr, sgs
from boonta.curricula.league import MainExploiter, MainPlayer
from boonta.curricula.neupl import FictitiousPlay, PSRONash
from boonta.curricula.plr import (
    PLR,
    LevelBuffer,
    maximum_monte_carlo,
    positive_value_loss,
)
from boonta.curricula.sgs import SGS, SGSState
from boonta.environments.environment import Environment
from boonta.environments.spaces import Space
from boonta.environments.wrappers import RecordEpisodeStatistics, SameStepAutoReset
from boonta.loggers.orbax import OrbaxLogger
from boonta.networks import (
    ActorCritic,
    Categorical,
    FeatureExtractor,
    Network,
    SquashedGaussian,
)
from boonta.networks.layers import Parameter
from boonta.podracers import anakin
from boonta.utils import get_partition_spec, load_checkpoint, mesh


def test_rank_weights_are_inverse_ranks_sharpened_by_the_temperature():
    scored = plr_buffer([3.0, 1.0, 2.0, 7.0], [0, 0, 0, 0], 3, 0)
    np.testing.assert_allclose(
        plr_pit().rank_weights(scored), np.array([6, 2, 3, 0]) / 11, rtol=1e-6
    )
    np.testing.assert_allclose(
        plr_pit(temperature=0.5).rank_weights(scored),
        np.array([36, 4, 9, 0]) / 49,
        rtol=1e-6,
    )


def test_staleness_weights_follow_episodes_since_each_level_was_played():
    played = plr_buffer([0.0] * 4, [2, 5, 0, 9], 3, 6)
    np.testing.assert_allclose(
        plr_pit().staleness_weights(played), np.array([4, 1, 6, 0]) / 11, rtol=1e-6
    )


def test_staleness_is_uniform_over_the_buffer_when_nothing_is_stale():
    played = plr_buffer([0.0] * 4, [6, 6, 6, 0], 3, 6)
    np.testing.assert_allclose(
        plr_pit().staleness_weights(played), [1 / 3, 1 / 3, 1 / 3, 0]
    )


def test_priority_mixes_rank_and_staleness():
    weights = plr_pit().replay_weights(
        plr_buffer([3.0, 1.0, 2.0, 7.0], [2, 5, 0, 9], 3, 6)
    )
    np.testing.assert_allclose(weights, np.array([5.4, 1.7, 3.9, 0.0]) / 11, rtol=1e-6)


def test_an_empty_buffer_has_no_weight():
    np.testing.assert_array_equal(
        plr_pit().replay_weights(plr_buffer([0.0, 0.0, 0.0], [0, 0, 0], 0, 0)), 0.0
    )


def plr_rollout():
    theta = jnp.array([[2, 2, -1], [2, 2, 0], [5, 2, 0], [5, 2, 0]])
    done = jnp.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0]], bool)
    reward = jnp.array(
        [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [3.0, 5.0, 0.0]]
    )
    advantages = jnp.array(
        [[1.0, 0.5, 9.0], [-1.0, 0.5, 0.0], [2.0, -3.0, 0.0], [4.0, 9.0, 0.0]]
    )
    values = jnp.array(
        [[1.0, 3.0, 9.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0], [2.0, 9.0, 0.0]]
    )
    pad = lambda leaf: jnp.concatenate([jnp.zeros_like(leaf[:1]), leaf], axis=0)
    timesteps = Timestep(
        obs=jnp.zeros((5, 3)),
        reward=pad(reward),
        terminated=pad(done),
        truncated=jnp.zeros((5, 3), bool),
        info={"theta": pad(theta)},
    )
    return Trajectory(timesteps=timesteps, actions=None, aux={}), values, advantages


def test_each_finished_episode_is_scored_on_the_level_it_played():
    transitions, values, advantages = plr_rollout()
    counted = jax.tree.map(
        np.asarray, plr_pit().score_episodes(transitions, values, advantages)
    )
    np.testing.assert_array_equal(counted.episodes, [0, 0, 2, 0, 0, 1])
    np.testing.assert_allclose(counted.regret[[2, 5]], [0.5 + 1 / 3, 3.0], rtol=1e-6)
    np.testing.assert_allclose(counted.value[[2, 5]], [5.0, 1.0], rtol=1e-6)
    np.testing.assert_array_equal(counted.returns[[2, 5]], [3.0, 3.0])
    assert np.isneginf(counted.returns[0])


def test_scores_are_the_positive_value_loss_or_the_maximum_monte_carlo_regret():
    transitions, values, advantages = plr_rollout()
    counted = plr_pit().score_episodes(transitions, values, advantages)
    returns = jnp.full(6, -jnp.inf).at[2].set(4.0)
    regret = np.asarray(positive_value_loss(counted, returns))
    monte_carlo = np.asarray(maximum_monte_carlo(counted, returns))
    np.testing.assert_allclose(regret[[2, 5]], [5 / 12, 3.0], rtol=1e-6)
    np.testing.assert_allclose(monte_carlo[[2, 5]], [1.5, 2.0], rtol=1e-6)


def plr_buffer(scores, timestamps, num_levels, episodes, levels=None, admit=False):
    buffer_size = len(scores)
    return LevelBuffer(
        levels=levels,
        scores=jnp.array(scores, jnp.float32),
        timestamps=jnp.array(timestamps, jnp.int32),
        returns=jnp.full(buffer_size, -jnp.inf),
        num_levels=jnp.int32(num_levels),
        episodes=jnp.int32(episodes),
        admit=jnp.bool_(admit),
        level_indices=jnp.zeros(3, jnp.int32),
    )


def plr_pit(buffer_size=3, num_envs=3, temperature=1.0):
    return PLR(
        None,
        buffer_size=buffer_size,
        num_envs=num_envs,
        replay_probability=0.5,
        staleness_coefficient=0.3,
        temperature=temperature,
        min_length=1,
        gamma=0.99,
        gae_lambda=0.95,
        generate_level=lambda key: jax.random.uniform(key),
        score=positive_value_loss,
    )


def plr_fresh(scores):
    scored = jnp.array(scores, jnp.float32)
    counted = (
        plr_pit().score_episodes(*plr_rollout()).replace(returns=jnp.zeros(len(scores)))
    )
    return scored, counted


def test_a_fresh_level_replaces_the_lowest_weighted_level_only_if_it_scores_higher():
    levels = jnp.arange(6.0) * 10
    scored, counted = plr_fresh([0, 0, 0, 2.0, 0.5, -jnp.inf])
    state, num_admitted = plr_pit().admit(
        plr_buffer([1.0, 5.0, 3.0], [10, 10, 10], 3, 10, levels, admit=True),
        counted,
        scored,
    )
    np.testing.assert_array_equal(state.scores, [2.0, 5.0, 3.0])
    np.testing.assert_array_equal(state.levels[:3], [30.0, 10.0, 20.0])
    np.testing.assert_array_equal(state.timestamps, [11, 10, 10])
    assert int(state.episodes) == 13 and int(num_admitted) == 1


def test_any_scored_fresh_level_enters_a_buffer_that_is_not_full():
    levels = jnp.arange(6.0) * 10
    scored, counted = plr_fresh([0, 0, 0, -5.0, -jnp.inf, -jnp.inf])
    state, num_admitted = plr_pit().admit(
        plr_buffer([7.0, -jnp.inf, -jnp.inf], [0, 0, 0], 1, 3, levels, admit=True),
        counted,
        scored,
    )
    assert int(state.num_levels) == 2 and int(num_admitted) == 1
    np.testing.assert_array_equal(state.scores[:2], [7.0, -5.0])
    np.testing.assert_array_equal(state.levels[1], 30.0)


def test_nothing_is_admitted_after_a_replay_rollout():
    levels = jnp.arange(6.0) * 10
    scored, counted = plr_fresh([0, 0, 0, 9.0, 9.0, 9.0])
    state, num_admitted = plr_pit().admit(
        plr_buffer([1.0, -jnp.inf, -jnp.inf], [0, 0, 0], 1, 3, levels),
        counted,
        scored,
    )
    assert (
        int(state.num_levels) == 1
        and int(num_admitted) == 0
        and int(state.episodes) == 3
    )


def test_a_replayed_level_takes_its_new_score_and_best_return():
    counted = (
        plr_pit()
        .score_episodes(*plr_rollout())
        .replace(
            episodes=jnp.array([0, 2, 0, 0, 0, 0], jnp.float32),
            returns=jnp.array([0, 4.0, 0, 0, 0, 0]),
        )
    )
    scored = jnp.array([0, 9.0, 0, 0, 0, 0])
    state = plr_pit().update_scores(
        plr_buffer([1.0, 5.0, 3.0], [1, 2, 3], 3, 10), counted, scored
    )
    np.testing.assert_array_equal(state.scores, [1.0, 9.0, 3.0])
    np.testing.assert_array_equal(state.returns[1], 4.0)
    np.testing.assert_array_equal(state.timestamps, [1, 2, 3])


def test_each_replay_draw_counts_an_episode_and_marks_its_level_as_just_played():
    state = plr_pit(num_envs=4).sample_levels(
        plr_buffer([1.0, 5.0, 3.0], [10, 10, 10], 3, 10), jax.random.key(0)
    )
    assert int(state.episodes) == 14 and not state.admit
    indices = np.asarray(state.level_indices)
    assert set(indices) <= {0, 1, 2}
    assert int(state.timestamps[indices[-1]]) == 14


def test_replay_draws_only_from_the_filled_part_of_the_buffer():
    state = plr_pit(num_envs=8).sample_levels(
        plr_buffer([1.0, 5.0, 3.0], [0, 0, 0], 1, 0), jax.random.key(0)
    )
    np.testing.assert_array_equal(state.level_indices, 0)
    assert int(state.timestamps[0]) == 8


def plr_ppo():
    environment = Dial()
    return PPO(
        num_minibatches=2,
        num_epochs=1,
        clip_coefficient=0.2,
        clip_value_loss=True,
        entropy_coefficient=0.01,
        value_coefficient=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        network=Network(
            feature_extractor=zoo.encoder(),
            head=ActorCritic(actor=zoo.policy(environment), critic=nn.Dense(1)),
        ),
        optimizer=zoo.adam(),
    )


def played(theta, cut=1):
    terminated = jnp.zeros((5, 4), bool).at[-1].set(True).at[1].set(True)
    timesteps = Timestep(
        obs=jax.random.normal(jax.random.key(0), (5, 4, 3)),
        reward=jnp.ones((5, 4)),
        terminated=terminated,
        truncated=jnp.zeros((5, 4), bool),
        info={"theta": jnp.full((5, 4), theta, jnp.int32).at[1].set(cut)},
    )
    aux = {"log_prob": jnp.full((4, 4), -0.7), "value": jnp.zeros((4, 4))}
    return Trajectory(
        timesteps=timesteps, actions=jnp.zeros((4, 4), jnp.int32), aux=aux
    )


def test_the_cut_that_opens_a_rollout_is_never_scored():
    empty = plr_buffer([-jnp.inf, -jnp.inf], [0, 0], 0, 0, jnp.arange(4.0) * 10, True)
    state = plr_pit(buffer_size=2, num_envs=2).update(
        empty, jax.random.key(0), played(3, cut=2), None
    )
    assert int(state.num_levels) == 1
    assert float(state.levels[0]) == 30.0


class Blink(Dial):
    def step(self, key, state, action):
        state, timestep = super().step(key, state, action)
        return state, timestep.replace(terminated=state.clock >= 2.0)


def test_plr_fills_its_buffer_beneath_the_episode_statistics():
    algorithm = plr_ppo()
    environment = SameStepAutoReset(Blink(), 8)
    algorithm, environment, pit = plr.make(
        algorithm,
        environment,
        buffer_size=4,
        replay_probability=0.5,
        staleness_coefficient=0.3,
        temperature=1.0,
        min_length=2,
        gamma=0.99,
        gae_lambda=0.95,
        generate_level=lambda key: jax.random.uniform(key, minval=1.0, maxval=2.0),
    )
    environment = RecordEpisodeStatistics(environment)
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(algorithm, environment, rollout_length=8, pit=pit)
    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 12 * podracer.batch_size)
    sizes = np.asarray(logs["buffer/num_levels"])
    assert sizes.ravel()[-1] == 4
    assert (np.asarray(logs["mu/fraction"]) > 0).any()
    played_levels = np.asarray(state.environment_state.env_state.level_indices)
    assert np.all(played_levels >= 0)
    assert int(state.pit_state.num_levels) == 4

    evaluated, _ = podracer.evaluate(
        state,
        jax.random.key(2),
        4 * podracer.environment.num_envs * podracer.environment.num_agents,
    )
    for kept, held in zip(
        jax.tree.leaves(state.pit_state), jax.tree.leaves(evaluated.pit_state)
    ):
        np.testing.assert_array_equal(kept, held)
    np.testing.assert_array_equal(
        evaluated.environment_state.env_state.weights.argmax(axis=-1),
        state.pit_state.level_indices,
    )


def sgs_pit(
    num_levels=3,
    num_envs=4,
    window=100,
    target_success_rate=0.5,
    concentration=2.0,
    epsilon=1e-4,
    temperature=1.0,
    threshold=0.0,
    success_key=None,
):
    return SGS(
        None,
        num_levels=num_levels,
        num_envs=num_envs,
        window=window,
        target_success_rate=target_success_rate,
        concentration=concentration,
        epsilon=epsilon,
        temperature=temperature,
        generate_level=lambda key: jax.random.uniform(key),
        threshold=threshold,
        success_key=success_key,
    )


def sgs_state(rates, window=100):
    rates = jnp.asarray(rates, jnp.float32)
    num_levels, *_ = rates.shape
    hits = jnp.round(rates * window).astype(jnp.int32)
    outcomes = (jnp.arange(window)[None, :] < hits[:, None]).astype(jnp.float32)
    return SGSState(
        levels=jnp.zeros(num_levels, jnp.float32),
        outcomes=outcomes,
        cursors=jnp.zeros(num_levels, jnp.int32),
        num_episodes=jnp.full(num_levels, window, jnp.int32),
        episode_returns=jnp.zeros(1, jnp.float32),
    )


def test_sgs_weights_match_the_papers_published_nut_on_bolt_trace():
    successes = jnp.array([0, 9, 27, 51, 52, 57, 59, 32])
    pit = sgs_pit(
        num_levels=8,
        window=64,
        target_success_rate=0.5,
        concentration=1.0,
        epsilon=1e-4,
        temperature=2.0,
    )
    weights = np.asarray(pit.sampling_weights(sgs_state(successes / 64, window=64)))
    np.testing.assert_allclose(
        weights[:-1] / weights[-1],
        [0.14, 0.83, 0.99, 0.90, 0.88, 0.79, 0.73],
        atol=0.005,
    )


def test_sgs_floor_keeps_unsolved_levels_reachable_at_high_concentration():
    pit = sgs_pit(
        target_success_rate=0.66, concentration=5.0, epsilon=1e-8, temperature=2.0
    )
    weights = np.asarray(pit.sampling_weights(sgs_state([0.0, 0.66, 1.0])))
    assert weights[0] / weights[1] > 1e-4


def test_sgs_beta_weights_peak_at_target_and_keep_a_nonzero_floor():
    rates = [0.0, 0.5, 1.0]
    weights = np.asarray(sgs_pit().sampling_weights(sgs_state(rates)))
    np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
    assert weights[1] > 0.99
    assert weights[0] > 0.0 and weights[2] > 0.0
    np.testing.assert_allclose(weights[0], weights[2], rtol=1e-6)

    sfl = np.asarray(
        sgs_pit(
            target_success_rate=0.5, concentration=2.0, epsilon=1e-12
        ).sampling_weights(sgs_state([0.0, 0.25, 0.5]))
    )
    np.testing.assert_allclose(
        sfl, np.array([0.0, 0.1875, 0.25]) / 0.4375, rtol=1e-5, atol=1e-6
    )

    shifted = np.asarray(
        sgs_pit(
            target_success_rate=0.7, concentration=4.0, epsilon=1e-4
        ).sampling_weights(sgs_state([0.4, 0.7, 0.95]))
    )
    assert shifted[1] > shifted[0] and shifted[1] > shifted[2]

    uniform = np.asarray(sgs_pit(concentration=0.0).sampling_weights(sgs_state(rates)))
    np.testing.assert_allclose(uniform, np.full(3, 1 / 3), rtol=1e-6)


def test_sgs_records_multiple_episodes_per_slot_without_collisions_or_cut_leakage():
    pit = sgs_pit(num_levels=3, num_envs=3, window=3, target_success_rate=0.5)
    state = pit.init(jax.random.key(0), None)
    theta = jnp.array(
        [
            [-1, 0, 2],
            [0, 0, 2],
            [0, 0, 2],
        ],
        jnp.int32,
    )
    done = jnp.array(
        [
            [True, True, False],
            [True, True, True],
            [True, True, False],
        ],
        bool,
    )
    reward = jnp.array(
        [
            [5.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        jnp.float32,
    )
    pad = lambda leaf: jnp.concatenate([jnp.zeros_like(leaf[:1]), leaf], axis=0)
    trajectory = Trajectory(
        timesteps=Timestep(
            obs=jnp.zeros((4, 3)),
            reward=pad(reward),
            terminated=pad(done),
            truncated=jnp.zeros((4, 3), bool),
            info={"theta": pad(theta)},
        ),
        actions=None,
        aux={},
    )
    episode_returns, level_indices, successes = pit.score_episodes(state, trajectory)
    updated, num_new = pit.update_scores(
        state.replace(episode_returns=episode_returns), level_indices, successes
    )
    np.testing.assert_array_equal(num_new, [5, 0, 1])
    np.testing.assert_array_equal(updated.num_episodes, [5, 0, 1])
    np.testing.assert_array_equal(updated.cursors, [2, 0, 1])
    rates = np.asarray(pit.success_rates(updated))
    np.testing.assert_allclose(rates, [2 / 3, 0.5, 1.0], rtol=1e-6)
    weights = np.asarray(pit.sampling_weights(updated))
    assert weights[1] > weights[0] > weights[2] > 0.0


def test_sgs_carries_partial_returns_across_rollouts_and_supports_info_flag():
    def step_trajectory(reward, done, theta, flag):
        pad = lambda leaf: jnp.concatenate([jnp.zeros_like(leaf[:1]), leaf], axis=0)
        return Trajectory(
            timesteps=Timestep(
                obs=jnp.zeros((2, 2)),
                reward=pad(jnp.array([reward], jnp.float32)),
                terminated=pad(jnp.array([done], bool)),
                truncated=jnp.zeros((2, 2), bool),
                info={
                    "theta": pad(jnp.array([theta], jnp.int32)),
                    "GoalR": pad(jnp.array([flag], jnp.float32)),
                },
            ),
            actions=None,
            aux={},
        )

    pit = sgs_pit(num_levels=2, num_envs=2, window=4, threshold=1.5)
    state = pit.init(jax.random.key(0), None)
    episode_returns, level_indices, successes = pit.score_episodes(
        state, step_trajectory([1.0, 0.5], [False, False], [0, 1], [0, 0])
    )
    state, num_new = pit.update_scores(
        state.replace(episode_returns=episode_returns), level_indices, successes
    )
    np.testing.assert_array_equal(num_new, [0, 0])
    np.testing.assert_allclose(state.episode_returns, [1.0, 0.5])

    episode_returns, level_indices, successes = pit.score_episodes(
        state, step_trajectory([1.0, 0.5], [True, True], [0, 1], [0, 0])
    )
    state, num_new = pit.update_scores(
        state.replace(episode_returns=episode_returns), level_indices, successes
    )
    np.testing.assert_array_equal(num_new, [1, 1])
    np.testing.assert_allclose(state.episode_returns, [0.0, 0.0])
    np.testing.assert_allclose(pit.success_rates(state), [1.0, 0.0], rtol=1e-6)

    flagged = sgs_pit(num_levels=2, num_envs=2, window=4, success_key="GoalR")
    flagged_state = flagged.init(jax.random.key(0), None)
    episode_returns, level_indices, successes = flagged.score_episodes(
        flagged_state, step_trajectory([0.0, 5.0], [True, True], [0, 1], [1.0, 0.0])
    )
    flagged_state, _ = flagged.update_scores(
        flagged_state.replace(episode_returns=episode_returns),
        level_indices,
        successes,
    )
    np.testing.assert_allclose(
        flagged.success_rates(flagged_state), [1.0, 0.0], rtol=1e-6
    )


class Frontier(Dial):
    def step(self, key, state, action):
        state, timestep = super().step(key, state, action)
        done = state.clock >= 2.0
        won = jax.random.uniform(key) < state.params
        return state, timestep.replace(
            reward=jnp.where(done & won, 1.0, 0.0), terminated=done
        )


def test_sgs_concentrates_sampling_on_frontier_levels_with_anakin_and_sharding():
    rates = jnp.array([0.0, 0.5, 1.0], jnp.float32)

    def generate(key):
        return rates[jax.random.randint(key, (), 0, 3)]

    environment = SameStepAutoReset(Frontier(), 16)
    algorithm, environment, pit = sgs.make(
        SkillAlgorithm(delta=0.0),
        environment,
        num_levels=3,
        window=64,
        target_success_rate=0.5,
        concentration=2.0,
        epsilon=1e-3,
        generate_level=generate,
    )
    environment = RecordEpisodeStatistics(environment)
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(algorithm, environment, rollout_length=1, pit=pit)
    state = podracer.init(jax.random.key(0))
    state = jax.jit(lambda key, state: pit(key, state))(
        jax.random.key(3),
        state.replace(pit_state=state.pit_state.replace(levels=rates)),
    )
    specs = get_partition_spec(state).pit_state
    assert specs.levels == P()
    assert specs.outcomes == P()
    assert specs.cursors == P()
    assert specs.num_episodes == P()
    assert specs.episode_returns == P("data")

    state, logs = podracer.train(state, jax.random.key(1), 60)
    pit_state = state.pit_state
    assert np.all(np.asarray(pit_state.num_episodes) > 0)
    weights = np.asarray(pit.sampling_weights(pit_state))
    assert weights[1] > weights[0] and weights[1] > weights[2]
    assert np.isfinite(np.asarray(logs["sgs/weighted_success_rate"])).all()
    assert float(np.asarray(logs["sgs/visited_fraction"]).ravel()[-1]) == 1.0
    assert float(np.asarray(logs["sgs/effective_levels"]).ravel()[-1]) < 2.5

    evaluated, _ = podracer.evaluate(state, jax.random.key(2), 16)
    for kept, held in zip(
        jax.tree.leaves(state.pit_state), jax.tree.leaves(evaluated.pit_state)
    ):
        np.testing.assert_array_equal(kept, held)


@struct.dataclass(frozen=True)
class SkillState:
    params: jax.Array
    step: jax.Array


@dataclass
class SkillAlgorithm:
    delta: float = 1.0

    def init(self, key, timestep):
        return (
            SkillState(
                params=jnp.zeros((1,), jnp.float32),
                step=jnp.array(0, jnp.int32),
            ),
            None,
        )

    def step(self, state, carry, key, timestep, temperature=1.0):
        batch, *_ = timestep.terminated.shape
        action = jnp.broadcast_to(state.params, (batch,))
        return state, carry, action, {}

    def update(self, state, key, transitions):
        return state.replace(params=state.params + self.delta), {}


@struct.dataclass(frozen=True)
class DuelState:
    clock: jax.Array


class DuelEnv(Environment):
    num_agents = 2

    def __init__(self, num_envs: int, horizon: int = 2):
        self.num_envs = num_envs
        self.horizon = horizon

    def observation_space(self):
        return Space(shape=(2, 1), dtype=jnp.float32, low=0.0, high=1.0)

    def action_space(self):
        return Space(
            shape=(2,), dtype=jnp.float32, low=-jnp.ones((2,)), high=jnp.ones((2,))
        )

    def _timestep(self, action, done):
        margin = jnp.tanh(action[..., 0] - action[..., 1])
        reward = jnp.where(
            done[:, None],
            jnp.stack([margin, -margin], axis=-1),
            jnp.zeros((self.num_envs, 2), jnp.float32),
        )
        flags = jnp.stack([done, done], axis=-1)
        return Timestep(
            obs=jnp.zeros((self.num_envs, 2, 1), jnp.float32),
            reward=reward,
            terminated=flags,
            truncated=jnp.zeros_like(flags),
            info=None,
        )

    def init(self, key):
        clock = jnp.zeros((self.num_envs,), jnp.int32)
        return DuelState(clock), self._timestep(
            jnp.zeros((self.num_envs, 2), jnp.float32),
            jnp.zeros((self.num_envs,), bool),
        )

    def step(self, key, state, action):
        clock = state.clock + 1
        done = clock >= self.horizon
        return DuelState(jnp.where(done, 0, clock)), self._timestep(action, done)


def build_duel(learners, num_envs=16, capacity=8, references=(), oracle=None, **kwargs):
    jax.set_mesh(mesh(1))
    roster, env, pit = league.make(
        oracle or SkillAlgorithm(),
        DuelEnv(num_envs=num_envs, horizon=2),
        learners=learners,
        capacity=capacity,
        references=references,
        **kwargs,
    )
    return anakin.Anakin(roster, env, rollout_length=4, pit=pit)


def test_event_driven_ewma_never_decays_unplayed_and_counts_self_play_once():
    podracer = build_duel(
        [MainPlayer(self_play_probability=1.0)],
        num_envs=8,
        capacity=4,
        lanes=2,
        window=10.0,
        references=[jnp.array([-5.0], jnp.float32)],
    )
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[0, 1].set(0.85),
        num_games=state.pit_state.num_games.at[0, 1].set(4.0),
    )
    state = state.replace(pit_state=pit)

    state, _ = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    pit = state.pit_state
    assert float(pit.winrates[0, 1]) == pytest.approx(0.85, abs=1e-6)
    assert float(pit.num_games[0, 1]) == pytest.approx(4.0, abs=1e-6)
    assert float(pit.num_games[0, 0]) == pytest.approx(10.0, abs=1e-6)
    assert float(pit.winrates[0, 0]) == pytest.approx(0.5, abs=1e-5)


def test_stale_mask_discards_interrupted_episodes_after_swap():
    podracer = build_duel([MainPlayer()], num_envs=8, capacity=4, lanes=1, window=100.0)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        opponents=jnp.array([[1]], jnp.int32),
        episode_returns=jnp.full((8, 1, 1), jnp.nan, jnp.float32),
    )
    rewards = jnp.stack([jnp.full((8,), -1.0), jnp.full((8,), 1.0)], axis=0)
    done = jnp.ones((2, 8), bool)
    pit, lane_outcomes, lane_num_episodes = pit.record(rewards, done, window=100.0)
    assert float(lane_num_episodes[0, 0]) == pytest.approx(8.0)
    assert float(lane_outcomes[0, 0]) == pytest.approx(8.0)
    assert bool(jnp.all(jnp.isfinite(pit.episode_returns)))
    assert float(pit.winrates[0, 1]) == pytest.approx(1.0)


def test_main_player_match_mixes_self_play_and_pfsp():
    role = MainPlayer(self_play_probability=0.35, max_rounds=10)
    winrates = jnp.array([0.5, 0.5, 0.0, 0.0], jnp.float32)
    valid = jnp.array([True, True, False, False])
    probs = role.match(winrates, valid, 0)
    assert float(probs.sum()) == pytest.approx(1.0)
    assert float(probs[0]) == pytest.approx(0.35 + 0.65 * 0.5)
    assert float(probs[1]) == pytest.approx(0.65 * 0.5)
    assert float(probs[2]) == 0.0


def test_exploiter_reset_clears_winrate_and_does_not_retrigger_threshold():
    learners = [
        MainPlayer(max_rounds=100),
        MainExploiter(min_winrate=0.65, max_rounds=100, min_games=4.0),
    ]
    podracer = build_duel(
        learners,
        num_envs=16,
        capacity=8,
        lanes=2,
        match_interval=1,
        window=20.0,
        oracle=SkillAlgorithm(delta=0.0),
    )
    state = podracer.init(jax.random.key(0))
    alg = state.algorithm_state.algorithm_states
    params = alg.params.at[1].set(5.0)
    state = state.replace(
        algorithm_state=state.algorithm_state.replace(
            algorithm_state=state.algorithm_state.algorithm_state.replace(
                algorithm_states=alg.replace(params=params)
            )
        )
    )
    state, logs1 = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    assert float(logs1["learner_1/num_admitted"][0]) == 1.0
    assert float(state.algorithm_state.algorithm_states.params[1, 0]) == pytest.approx(
        0.0
    )
    assert float(state.pit_state.winrates[1, 0]) == pytest.approx(0.5)
    assert float(state.pit_state.num_games[1, 0]) == pytest.approx(0.0)
    assert not bool(state.pit_state.resets.any())

    state, logs2 = podracer.train(state, jax.random.key(2), 3 * podracer.batch_size)
    assert float(np.asarray(logs2["learner_1/num_admitted"]).sum()) == 0.0


def test_live_only_min_winrate_requires_all_live_targets():
    learners = [
        MainPlayer(max_rounds=100),
        MainPlayer(max_rounds=100),
        MainExploiter(targets=(0, 1), min_winrate=0.65, max_rounds=None, min_games=5.0),
    ]
    podracer = build_duel(learners, num_envs=24, capacity=8, lanes=2)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[2, 0].set(0.9),
        num_games=state.pit_state.num_games.at[2, 0].set(10.0),
    )
    valid = jnp.arange(8) < pit.num_policies
    probs = learners[2].match(pit.winrates[2], valid, 2)
    assert not bool(
        learners[2].admit(probs, pit.winrates[2], pit.num_games[2], jnp.int32(1))
    )
    pit = pit.replace(
        winrates=pit.winrates.at[2, 1].set(0.75),
        num_games=pit.num_games.at[2, 1].set(10.0),
    )
    probs = learners[2].match(pit.winrates[2], valid, 2)
    assert bool(
        learners[2].admit(probs, pit.winrates[2], pit.num_games[2], jnp.int32(1))
    )


def test_archive_eviction_preserves_pinned_and_clears_overwritten_column():
    podracer = build_duel(
        [MainPlayer(self_play_probability=0.5, max_rounds=1)],
        num_envs=8,
        capacity=4,
        lanes=2,
        match_interval=1,
        references=[jnp.array([-99.0], jnp.float32)],
    )
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    assert int(state.pit_state.num_policies) == 4
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[0, 2].set(0.95).at[0, 3].set(0.20),
        num_games=state.pit_state.num_games.at[0, 2].set(20.0).at[0, 3].set(20.0),
    )
    state = state.replace(pit_state=pit)

    state, logs = podracer.train(state, jax.random.key(2), 1 * podracer.batch_size)
    assert float(logs["learner_0/num_admitted"][0]) == 1.0
    assert float(state.pit_state.params[1, 0]) == pytest.approx(-99.0)
    assert float(state.pit_state.winrates[0, 2]) == pytest.approx(0.5)
    assert float(state.pit_state.num_games[0, 2]) == pytest.approx(0.0)
    assert float(state.pit_state.num_games[0, 3]) >= 20.0


def test_league_config_instantiates_the_learners_it_is_given():
    config = OmegaConf.load(
        Path(__file__).parents[1] / "hangar/config/curriculum/league.yaml"
    )
    config.learners = [
        {"_target_": "boonta.curricula.league.MainPlayer"},
        {"_target_": "boonta.curricula.league.MainExploiter"},
    ]
    make = instantiate(config)
    assert make.func is league.make
    learners = make.keywords["learners"]
    assert isinstance(learners[0], MainPlayer)
    assert isinstance(learners[1], MainExploiter)


@struct.dataclass
class TwoAgentSlabState:
    clock: jax.Array


class TwoAgentSlab(Environment):
    num_agents = 2

    def __init__(self, num_envs: int, horizon: int = 8):
        self.num_envs = num_envs
        self.horizon = horizon

    def observation_space(self):
        return Space(
            shape=(2, 4),
            dtype=jnp.float32,
            low=jnp.full((2, 4), -2.0),
            high=jnp.full((2, 4), 2.0),
        )

    def action_space(self):
        return Space(
            shape=(2, 2),
            dtype=jnp.float32,
            low=-jnp.ones((2, 2)),
            high=jnp.ones((2, 2)),
        )

    def init(self, key):
        zeros_obs = jnp.zeros((self.num_envs, 2, 4), jnp.float32)
        zeros_r = jnp.zeros((self.num_envs, 2), jnp.float32)
        flags = jnp.zeros((self.num_envs, 2), jnp.bool_)
        return TwoAgentSlabState(jnp.zeros((self.num_envs,), jnp.int32)), Timestep(
            obs=zeros_obs,
            reward=zeros_r,
            terminated=flags,
            truncated=flags,
            info={"violations": jnp.zeros((self.num_envs, 2, 2), jnp.float32)},
        )

    def step(self, key, state, action):
        clock = state.clock + 1
        done = clock >= self.horizon
        margin = jnp.tanh(action[:, 0, 0] - action[:, 1, 0])
        reward = jnp.where(
            done[:, None],
            jnp.stack([margin, -margin], axis=-1),
            jnp.zeros((self.num_envs, 2), jnp.float32),
        )
        violations = (jnp.abs(action) > 0.7).astype(jnp.float32)
        next_clock = jnp.where(done, jnp.int32(0), clock)
        obs = jnp.broadcast_to(
            (next_clock / self.horizon)[:, None, None], (self.num_envs, 2, 4)
        )
        term = jnp.broadcast_to(done[:, None], (self.num_envs, 2))
        return TwoAgentSlabState(next_clock), Timestep(
            obs=obs,
            reward=reward,
            terminated=term,
            truncated=jnp.zeros_like(term),
            info={"violations": violations},
        )


def build_sac_league(num_envs: int):
    envs_per_learner = num_envs // 2
    actor = Network(feature_extractor=zoo.encoder(), head=SquashedGaussian(nn.Dense(4)))
    algorithm = SAC(
        num_updates=1,
        gamma=0.95,
        tau=0.1,
        target_entropy=-2.0,
        actor=actor,
        critic=zoo.critics(),
        alpha=Parameter(),
        buffer=zoo.transitions(
            capacity=16 * envs_per_learner,
            batch_size=2 * envs_per_learner,
        ),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        alpha_optimizer=optax.adam(1e-3),
    )

    template = jax.jit(partial(actor.init, temperature=0.0))(
        jax.random.key(0), jnp.zeros((1, 4))
    )
    learners = [
        MainPlayer(max_rounds=2),
        MainExploiter(max_rounds=2, min_winrate=None),
    ]
    roster, env, pit = league.make(
        algorithm,
        TwoAgentSlab(num_envs=num_envs),
        learners=learners,
        capacity=8,
        lanes=2,
        match_interval=2,
        references=["stationary"],
        load=lambda ckpt: jax.tree.map(jnp.zeros_like, template),
        temperature=0.0,
    )
    jax.set_mesh(mesh(1))
    return anakin.Anakin(roster, env, rollout_length=4, pit=pit)


@pytest.mark.slow
def test_league_multi_lane_with_sac_and_checkpoint_roundtrip(tmp_path):
    train_podracer = build_sac_league(num_envs=16)
    state = train_podracer.init(jax.random.key(0))
    assert int(state.pit_state.num_policies) == 3
    assert state.pit_state.opponents.shape == (2, 2)
    assert state.pit_state.params["params"]["head"]["kernel"].dtype == jnp.float32

    state, logs = train_podracer.train(
        state, jax.random.key(1), 6 * train_podracer.batch_size
    )
    _, _ = train_podracer.evaluate(
        state,
        jax.random.key(2),
        8 * train_podracer.environment.num_envs * train_podracer.environment.num_agents,
    )
    train_podracer.close(state)

    assert int(state.pit_state.num_policies) > 3
    w = np.asarray(state.pit_state.winrates)
    assert np.all(np.isfinite(w)) and np.all((w >= 0.0) & (w <= 1.0))
    assert float(np.asarray(logs["learner_1/num_admitted"]).sum()) >= 1.0

    logger = OrbaxLogger(str(tmp_path / "ckpts"), best=False)
    ckpt_art = Checkpoint(fields=("algorithm_state", "pit_state"))(
        jax.random.key(0), train_podracer, state, {}
    )
    logger.log_artifact(ckpt_art, step=100)
    logger.finish()

    eval_podracer = build_sac_league(num_envs=16)
    eval_init = eval_podracer.init(jax.random.key(3))
    restored = load_checkpoint(str(tmp_path / "ckpts" / "latest" / "100"), eval_init)
    _, _ = eval_podracer.evaluate(
        restored,
        jax.random.key(4),
        8 * eval_podracer.environment.num_envs * eval_podracer.environment.num_agents,
    )
    eval_podracer.close(restored)

    np.testing.assert_allclose(
        np.asarray(
            restored.algorithm_state.algorithm_states.params["params"]["head"]["kernel"]
        ),
        np.asarray(
            state.algorithm_state.algorithm_states.params["params"]["head"]["kernel"]
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(restored.pit_state.winrates),
        np.asarray(state.pit_state.winrates),
        atol=1e-6,
    )


def test_main_exploiter_reset_clones_full_target_state_and_empties_buffers():
    podracer = build_sac_league(num_envs=8)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    before = state.algorithm_state.algorithm_states
    assert int(before.buffer_state.index[0]) > 0
    assert int(before.buffer_state.index[1]) > 0

    diverged = before.replace(
        critic_params=jax.tree.map(
            lambda x: x.at[0].add(3.0).at[1].add(-3.0), before.critic_params
        ),
    )
    state = state.replace(
        algorithm_state=state.algorithm_state.replace(
            algorithm_state=state.algorithm_state.algorithm_state.replace(
                algorithm_states=diverged
            )
        )
    )
    state, logs = podracer.train(state, jax.random.key(2), 1 * podracer.batch_size)
    assert float(logs["learner_1/num_admitted"][0]) == 1.0

    after = state.algorithm_state.algorithm_states
    for main, exploiter in zip(
        jax.tree.leaves(jax.tree.map(lambda x: x[0], after.critic_params)),
        jax.tree.leaves(jax.tree.map(lambda x: x[1], after.critic_params)),
    ):
        np.testing.assert_allclose(np.asarray(exploiter), np.asarray(main), atol=1e-6)
    assert int(after.buffer_state.index[1]) == 0
    assert int(after.buffer_state.size[1]) == 0
    assert int(after.buffer_state.size[0]) > 0
    podracer.close(state)


SIZE = 4
ROCK, PAPER, SCISSORS = 0, 1, 2
BEATS = jnp.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


@struct.dataclass(frozen=True)
class RockPaperScissorsState:
    clock: jax.Array


class RockPaperScissors(Environment):
    num_agents = 2

    def __init__(self, num_envs: int):
        self.num_envs = num_envs

    def observation_space(self):
        return Space((2, 1), jnp.float32, 0.0, 1.0)

    def action_space(self):
        return Space((2,), jnp.int32, 0, 2)

    def timestep(self, reward, done):
        flags = jnp.broadcast_to(done, (self.num_envs, 2))
        return Timestep(
            obs=jnp.zeros((self.num_envs, 2, 1), jnp.float32),
            reward=reward,
            terminated=flags,
            truncated=jnp.zeros_like(flags),
        )

    def init(self, key):
        zeros = jnp.zeros((self.num_envs, 2))
        return RockPaperScissorsState(jnp.int32(0)), self.timestep(zeros, True)

    def step(self, key, state, action):
        margin = BEATS[action[:, 0], action[:, 1]]
        reward = jnp.stack([margin, -margin], axis=-1)
        return state, self.timestep(reward, True)


class Conditioned(nn.Module):
    @nn.compact
    def __call__(self, obs, action=None, **kwargs):
        policy = jnp.concatenate([obs["observation"], obs["strategy"]], axis=-1)
        value = jnp.concatenate([policy, obs["opponent"]], axis=-1)
        return {
            "policy": nn.relu(nn.Dense(32)(nn.relu(nn.Dense(32)(policy)))),
            "value": nn.relu(nn.Dense(32)(value)),
        }


NETWORK = Network(
    feature_extractor=Conditioned(),
    head=ActorCritic(
        actor=Categorical(nn.Sequential([operator.itemgetter("policy"), nn.Dense(3)])),
        critic=nn.Sequential([operator.itemgetter("value"), nn.Dense(1)]),
    ),
)


def conditioned(obs, strategy, opponent):
    batch, *_ = obs.shape
    return condition(
        obs,
        jnp.broadcast_to(strategy, (batch, SIZE)),
        jnp.broadcast_to(opponent, (batch, SIZE)),
    )


def rock(params):
    def bias(path, leaf):
        if leaf.shape == (3,):
            return jnp.array([8.0, 0.0, 0.0], leaf.dtype)
        if leaf.ndim == 2:
            _, width = leaf.shape
            if width == 3:
                return jnp.zeros_like(leaf)
        return leaf

    return jax.tree_util.tree_map_with_path(bias, params)


def build_neupl(num_envs=128, groups=16, devices=1, **kwargs):
    jax.set_mesh(mesh(devices))
    algorithm = PPO(
        num_minibatches=4,
        num_epochs=4,
        clip_coefficient=0.2,
        clip_value_loss=True,
        entropy_coefficient=0.01,
        value_coefficient=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        network=NETWORK,
        optimizer=optax.adam(3e-3),
    )
    settings = {"solve_interval": 1, "evaluation_steps": 4, **kwargs}
    population, environment, pit = neupl.make(
        algorithm,
        RockPaperScissors(num_envs),
        size=SIZE,
        groups=groups,
        **settings,
    )
    return anakin.Anakin(population, environment, rollout_length=4, pit=pit)


def neupl_policy(state, index):
    obs = conditioned(
        jnp.zeros((1, 1)), state.pit_state.strategies[index], jnp.zeros((SIZE,))
    )
    dist, _ = NETWORK.apply(state.algorithm_state.params, obs, temperature=1.0)
    return np.asarray(dist.probs[0])


def test_psro_nash_responds_to_the_nash_of_the_policies_before_it():
    payoffs = jnp.array(
        [
            [0.0, -1.0, 1.0, 0.0],
            [1.0, 0.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    strategies = np.asarray(PSRONash()(payoffs))
    np.testing.assert_allclose(strategies[0], 0.0)
    np.testing.assert_allclose(strategies[1], [1.0, 0.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(strategies[2], [0.0, 1.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(strategies[3], [1 / 3, 1 / 3, 1 / 3, 0.0], atol=1e-3)
    assert np.allclose(np.triu(strategies), 0.0)


def test_psro_nash_splits_its_weight_evenly_between_duplicate_policies():
    rock_paper_scissors_scissors = jnp.array(
        [
            [0.0, -1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, -1.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    strategies = np.asarray(PSRONash()(rock_paper_scissors_scissors))
    np.testing.assert_allclose(
        strategies[4], [1 / 3, 1 / 3, 1 / 6, 1 / 6, 0.0], atol=2e-3
    )


def test_fictitious_play_responds_to_the_uniform_mixture_before_it():
    strategies = np.asarray(FictitiousPlay()(jnp.zeros((SIZE, SIZE))))
    np.testing.assert_allclose(strategies[0], 0.0)
    np.testing.assert_allclose(strategies[3], [1 / 3, 1 / 3, 1 / 3, 0.0])
    assert np.allclose(np.triu(strategies), 0.0)


def test_neural_population_conditions_each_interleaved_group_on_its_strategy_and_opponent():
    population = NeuralPopulation(None, size=3, groups=2)
    strategy = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    opponent = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    timestep = Timestep(
        obs=jnp.zeros((5, 4, 1)),
        terminated=jnp.zeros((5, 4), bool),
        truncated=jnp.zeros((5, 4), bool),
    )
    obs = population.conditioned(strategy, opponent, timestep).obs
    assert obs["observation"].shape == (5, 4, 1)
    np.testing.assert_allclose(obs["strategy"][2], strategy[jnp.array([0, 1, 0, 1])])
    np.testing.assert_allclose(obs["opponent"][2], opponent[jnp.array([0, 1, 0, 1])])


def test_record_counts_only_finished_episodes_and_keeps_payoffs_antisymmetric():
    podracer = build_neupl(num_envs=8, groups=2)
    pit = podracer.init(jax.random.key(0)).pit_state
    rewards = jnp.ones((3, 8))
    dones = jnp.zeros((3, 8), bool).at[1].set(True)
    pit, scores, counts = pit.record(
        jnp.array([1, 3], jnp.int32),
        jnp.array([0, 2], jnp.int32),
        rewards,
        dones,
        window=100.0,
    )
    np.testing.assert_allclose(counts, [4.0, 4.0])
    np.testing.assert_allclose(scores, [8.0, 8.0])
    assert float(pit.outcomes[1, 0]) == pytest.approx(2.0)
    np.testing.assert_allclose(pit.payoffs, -pit.payoffs.T)
    assert float(pit.payoffs[0, 1]) == pytest.approx(-2.0)


def test_evaluation_games_feed_the_payoffs_and_count_their_steps():
    podracer = build_neupl(num_envs=64, groups=16, evaluation_steps=3)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    assert float(state.pit_state.num_games.sum()) > 0
    rollout_steps = 2 * 4 * 64 * 2
    evaluation_steps = 2 * 3 * 64 * 2
    assert int(state.step) == rollout_steps + evaluation_steps


def test_a_policy_whose_strategy_moves_forgets_its_games():
    podracer = build_neupl(num_envs=8, groups=2, solve_interval=1)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        num_games=jnp.ones((SIZE, SIZE)),
        strategies=state.pit_state.strategies.at[2].set(0.0),
    )
    pit = podracer.pit.update(
        pit, jax.random.key(1), Trajectory(None, None, None), state.algorithm_state
    )
    moved = np.zeros(SIZE, bool)
    moved[2] = True
    forgotten = np.asarray(pit.num_games) == 0
    assert forgotten[moved].all() and forgotten[:, moved].all()


def test_learners_never_play_the_sink_and_only_face_earlier_policies():
    podracer = build_neupl(num_envs=64, groups=16)
    state = podracer.init(jax.random.key(0))
    for seed in range(1, 4):
        state, _ = podracer.train(state, jax.random.key(seed), 2 * podracer.batch_size)
        members = np.asarray(state.pit_state.members)
        opponents = np.asarray(state.pit_state.opponents)
        assert (members > 0).all()
        assert (opponents < members).all()
    np.testing.assert_allclose(
        state.algorithm_state.strategies, state.pit_state.strategies
    )
    np.testing.assert_array_equal(
        state.algorithm_state.algorithm_state.opponents, state.pit_state.opponents
    )


@pytest.mark.slow
def test_the_population_learns_the_rock_paper_scissors_cycle_from_a_rock_sink():
    template = NETWORK.init(
        jax.random.key(0),
        conditioned(jnp.zeros((1, 1)), jnp.zeros((SIZE,)), jnp.zeros((SIZE,))),
        temperature=1.0,
    )
    podracer = build_neupl(
        num_envs=256,
        groups=32,
        sink="rock",
        load=lambda _: jax.device_get(rock(template)),
        solve_interval=5,
    )
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 150 * podracer.batch_size)
    assert neupl_policy(state, 1)[PAPER] > 0.8
    assert neupl_policy(state, 2)[SCISSORS] > 0.8
    np.testing.assert_allclose(
        state.pit_state.strategies[1], [1.0, 0.0, 0.0, 0.0], atol=1e-3
    )
    assert float(state.pit_state.strategies[2, PAPER]) > 0.9


def test_neupl_runs_sharded_across_devices():
    podracer = build_neupl(num_envs=64, groups=8, devices=2)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    assert np.isfinite(np.asarray(state.pit_state.outcomes)).all()


def test_neupl_config_instantiates_the_curriculum():
    config = OmegaConf.load(
        Path(__file__).parents[1] / "hangar/config/curriculum/neupl.yaml"
    )
    make = instantiate(config)
    assert make.func is neupl.make
    assert isinstance(make.keywords["solver"], PSRONash)


def _prioritised_sac(num_envs=8, batch_size=8):
    from boonta.buffer import Buffer
    from boonta.networks.layers import Identity

    actor = Network(
        feature_extractor=FeatureExtractor(observation_extractor=nn.Dense(16)),
        head=SquashedGaussian(nn.Dense(2)),
    )
    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(), action_extractor=Identity()
        ),
        head=nn.vmap(
            nn.Sequential,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=2,
        )([nn.Dense(16), nn.relu, nn.Dense(1)]),
    )
    buffer = Buffer(
        max_size=32 * num_envs,
        batch_size=batch_size,
        sequence_length=1,
        min_size=num_envs,
        weight_exponent=0.6,
    )
    return SAC(
        actor=actor,
        critic=critic,
        alpha=Parameter(),
        buffer=buffer,
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        alpha_optimizer=optax.adam(1e-3),
        num_updates=2,
        gamma=0.99,
        tau=0.05,
        target_entropy=-1.0,
    )


def _prioritised_dqn(num_envs=8, batch_size=8):
    from boonta.buffer import Buffer
    from boonta.networks import EpsilonGreedy

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=nn.Dense(16)),
        head=EpsilonGreedy(nn.Dense(2)),
    )
    buffer = Buffer(
        max_size=32 * num_envs,
        batch_size=batch_size,
        sequence_length=1,
        min_size=num_envs,
        weight_exponent=0.6,
    )
    return DQN(
        network=network,
        exploration_schedule=optax.constant_schedule(0.2),
        buffer=buffer,
        optimizer=optax.adam(1e-3),
        num_updates=2,
        gamma=0.99,
        tau=0.05,
    )


def _sac_learnability(algorithm):
    return ler.continuous_learnability(
        policy=lambda state, obs: algorithm.actor.apply(
            state.params, obs, temperature=1.0
        ),
        critic=lambda state, obs, actions: algorithm.critic.apply(
            state.target_critic_params, obs, actions
        ),
    )


def _dqn_learnability(algorithm):
    return ler.discrete_learnability(
        policy=lambda state, obs: algorithm.network.apply(
            state.target_params,
            obs,
            temperature=algorithm.exploration_schedule(state.step),
        ),
    )


@pytest.mark.parametrize(
    "make,kwargs",
    [
        (per.make, {}),
        (ler.make, {"learnability": lambda s, t, k: jnp.ones(8)}),
    ],
)
def test_experience_replay_requires_a_prioritised_buffer(make, kwargs):
    from boonta.buffer import Buffer

    sac = _prioritised_sac()
    sac.buffer = Buffer(max_size=256, batch_size=8, sequence_length=1)
    with pytest.raises(AssertionError, match="weighted buffer"):
        make(sac, SameStepAutoReset(Dial(), 8), **kwargs)


def test_ler_top_k_priorities_cap_to_one_and_floor():
    wrapped = ler.LER(
        _prioritised_sac(),
        learnability=lambda s, t, k: jnp.ones(4),
        top_k_fraction=0.5,
        floor=0.2,
    )
    priorities = wrapped.priorities(jnp.array([0.1, 100.0, 0.2, 5.0]))
    np.testing.assert_allclose(priorities, jnp.array([0.2, 1.0, 0.2, 1.0]))


def test_ler_learnability_matches_exact_discrete_action_std():
    import distrax

    score = ler.discrete_learnability(
        policy=lambda state, obs: distrax.EpsilonGreedy(obs, 0.2)
    )
    obs = jnp.array([[[0.0, 2.0], [5.0, 5.0]], [[0.0, 0.0], [0.0, 0.0]]])
    timesteps = Timestep(
        obs=obs,
        reward=jnp.zeros((2, 2)),
        terminated=jnp.zeros((2, 2), bool),
        truncated=jnp.zeros((2, 2), bool),
        info={},
    )
    trajectory = Trajectory(
        timesteps=timesteps, actions=jnp.zeros((1, 2), jnp.int32), aux={}
    )
    scores = score(None, trajectory, jax.random.key(0))
    np.testing.assert_allclose(scores, jnp.array([0.6, 0.0]), atol=1e-5)


def test_ler_learnability_uses_twin_critic_covariance():
    import distrax

    def policy(state, obs):
        del state
        batch, *_ = obs.shape
        loc = jnp.zeros((batch, 1))
        return distrax.MultivariateNormalDiag(loc, jnp.ones_like(loc))

    def twin_critic(sign2: float):
        def critic(state, obs, actions):
            del state, obs
            q1 = 2.0 * actions[..., 0]
            q2 = sign2 * 2.0 * actions[..., 0]
            return jnp.stack([q1, q2], axis=0)[..., None]

        return critic

    timesteps = Timestep(
        obs=jnp.zeros((2, 3, 2)),
        reward=jnp.zeros((2, 3)),
        terminated=jnp.zeros((2, 3), bool),
        truncated=jnp.zeros((2, 3), bool),
        info={},
    )
    trajectory = Trajectory(timesteps=timesteps, actions=jnp.zeros((1, 3, 1)), aux={})

    agree = ler.continuous_learnability(policy, twin_critic(1.0), num_actions=64)
    disagree = ler.continuous_learnability(policy, twin_critic(-1.0), num_actions=64)
    s_agree = agree(None, trajectory, jax.random.key(0))
    s_disagree = disagree(None, trajectory, jax.random.key(0))
    assert bool((s_agree > 1.5).all())
    np.testing.assert_array_equal(s_disagree, jnp.zeros(3))


@pytest.mark.parametrize(
    "make,prefix,needs_learnability,kwargs",
    [
        (per.make, "per", False, {}),
        (ler.make, "ler", True, {"top_k_fraction": None}),
        (ler.make, "ler", True, {"top_k_fraction": 0.5, "num_batches": 1}),
        (ler.make, "ler", True, {"top_k_fraction": 0.5, "num_batches": None}),
    ],
)
def test_per_and_ler_train_sac(make, prefix, needs_learnability, kwargs):
    env = RecordEpisodeStatistics(SameStepAutoReset(Dial(), 8), gamma=0.99)
    algo = _prioritised_sac(num_envs=8, batch_size=8)
    extra = {"learnability": _sac_learnability(algo)} if needs_learnability else {}
    algo, env, pit = make(algo, env, **extra, **kwargs)
    podracer = anakin.Anakin(algo, env, rollout_length=1, pit=pit)
    with jax.set_mesh(mesh(1)):
        state = podracer.init(jax.random.key(0))
        state, logs = podracer.train(state, jax.random.key(1), 6 * podracer.batch_size)
        scores = np.asarray(logs[f"{prefix}/score"])
        priorities = np.asarray(logs[f"{prefix}/priority"])
        assert np.isfinite(scores).all()
        assert np.isfinite(priorities).all()
        evaluated, _ = podracer.evaluate(state, jax.random.key(2), 4 * 8)
        for before, after in zip(
            jax.tree.leaves(state.algorithm_state.buffer_state),
            jax.tree.leaves(evaluated.algorithm_state.buffer_state),
        ):
            np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("num_batches,expected", [(1, 1), (None, 2)])
def test_ler_slices_update_aux_to_num_batches(num_batches, expected):
    algo = _prioritised_sac(num_envs=8, batch_size=8)
    wrapped = ler.LER(
        algo, learnability=_sac_learnability(algo), num_batches=num_batches
    )
    env = SameStepAutoReset(Dial(), 8)
    _, timestep = env.init(jax.random.key(0))
    state, _ = wrapped.init(jax.random.key(1), timestep)
    timesteps = jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), timestep)
    trajectory = Trajectory(timesteps=timesteps, actions=jnp.zeros((1, 8, 1)), aux={})
    jaxpr = jax.make_jaxpr(wrapped.update)(state, jax.random.key(2), trajectory)

    def scan_lengths(closed_jaxpr):
        lengths = []
        for eqn in closed_jaxpr.eqns:
            if eqn.primitive.name == "scan":
                lengths.append(eqn.params["length"])
            elif eqn.primitive.name == "cond":
                for branch in eqn.params["branches"]:
                    lengths.extend(scan_lengths(branch))
        return lengths

    assert scan_lengths(jaxpr)[-1] == expected


@pytest.mark.parametrize(
    "make,prefix,needs_learnability",
    [(per.make, "per", False), (ler.make, "ler", True)],
)
def test_per_and_ler_train_dqn(make, prefix, needs_learnability):
    env = RecordEpisodeStatistics(
        SameStepAutoReset(Corridor(length=3, horizon=10), 8), gamma=0.99
    )
    algo = _prioritised_dqn(num_envs=8, batch_size=8)
    extra = {"learnability": _dqn_learnability(algo)} if needs_learnability else {}
    algo, env, pit = make(algo, env, **extra)
    podracer = anakin.Anakin(algo, env, rollout_length=1, pit=pit)
    with jax.set_mesh(mesh(1)):
        state = podracer.init(jax.random.key(0))
        state, logs = podracer.train(state, jax.random.key(1), 6 * podracer.batch_size)
        assert np.isfinite(np.asarray(logs[f"{prefix}/score"])).all()
        assert np.isfinite(np.asarray(logs[f"{prefix}/priority"])).all()
        state, _ = podracer.evaluate(state, jax.random.key(2), 4 * 8)


@pytest.mark.parametrize(
    "make,prefix,needs_learnability",
    [(per.make, "per", False), (ler.make, "ler", True)],
)
def test_per_and_ler_train_on_sebulba(make, prefix, needs_learnability):
    from boonta.podracers import sebulba

    num_actors = max(1, jax.device_count() - 1)
    env = RecordEpisodeStatistics(SameStepAutoReset(Dial(), 8), gamma=0.99)
    algo = _prioritised_sac(num_envs=num_actors * 8, batch_size=8)
    extra = {"learnability": _sac_learnability(algo)} if needs_learnability else {}
    algo, env, pit = make(algo, env, **extra)
    podracer = sebulba.Sebulba(algo, env, rollout_length=1, pit=pit)
    with jax.set_mesh(mesh(1)):
        state = podracer.init(jax.random.key(0))
        state, logs = podracer.train(state, jax.random.key(1), 6 * podracer.batch_size)
        assert np.isfinite(np.asarray(logs[f"{prefix}/score"])).all()
        assert np.isfinite(np.asarray(logs[f"{prefix}/priority"])).all()
        podracer.evaluate(state, jax.random.key(2), 4 * 8)
        podracer.close(state)


@pytest.mark.parametrize(
    "make,prefix,needs_learnability",
    [(per.make, "per", False), (ler.make, "ler", True)],
)
def test_per_and_ler_skip_weight_updates_during_warmup(
    make, prefix, needs_learnability
):
    from dataclasses import replace

    from boonta.podracers import sebulba

    num_actors = max(1, jax.device_count() - 1)
    env = RecordEpisodeStatistics(SameStepAutoReset(Dial(), 8), gamma=0.99)
    algo = _prioritised_sac(num_envs=num_actors * 8, batch_size=8)
    algo.buffer = replace(algo.buffer, min_size=2 * num_actors * 8)
    score_calls = []

    def learnability(state, trajectory, key):
        jax.debug.callback(lambda: score_calls.append(1))
        return _sac_learnability(algo)(state, trajectory, key)

    extra = {"learnability": learnability} if needs_learnability else {}
    algo, env, pit = make(algo, env, **extra)
    podracer = sebulba.Sebulba(algo, env, rollout_length=1, pit=pit)
    with jax.set_mesh(mesh(1)):
        state = podracer.init(jax.random.key(0))
        state, warmup_logs = podracer.train(
            state, jax.random.key(1), 1 * podracer.batch_size
        )
        jax.effects_barrier()
        assert not score_calls
        assert np.isnan(np.asarray(warmup_logs[f"{prefix}/score"])).all()
        assert np.isnan(np.asarray(warmup_logs[f"{prefix}/priority"])).all()

        state, trained_logs = podracer.train(
            state, jax.random.key(2), 2 * podracer.batch_size
        )
        jax.effects_barrier()
        if needs_learnability:
            assert len(score_calls) == 2
        assert np.isfinite(np.asarray(trained_logs[f"{prefix}/score"])).all()
        assert np.isfinite(np.asarray(trained_logs[f"{prefix}/priority"])).all()
        assert int(state.step) == 3 * podracer.batch_size
        podracer.close(state)


@pytest.mark.parametrize("name,cls", [("per", per.PER), ("ler", ler.LER)])
def test_per_and_ler_hydra_configs_instantiate(name, cls):
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[1]
        / "hangar"
        / "config"
        / "curriculum"
        / f"{name}.yaml"
    )
    cfg = OmegaConf.create({k: v for k, v in cfg.items() if k != "defaults"})
    env = SameStepAutoReset(Dial(), 8)
    algo = _prioritised_sac(num_envs=8, batch_size=8)
    curriculum = instantiate(cfg)
    if name == "ler":
        curriculum = partial(curriculum, learnability=_sac_learnability(algo))
    wrapped, _, _ = curriculum(algo, env)
    assert isinstance(wrapped, cls)
