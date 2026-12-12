from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.algorithms.ppo import PPO, PPOConfig
from boonta.algorithms.wrappers.neural_population import NeuralPopulation, condition
from boonta.curricula import neupl
from boonta.curricula.neupl import FictitiousPlay, PSRONash
from boonta.environments.environment import Environment
from boonta.environments.spaces import Space
from boonta.networks import ActorCritic, Categorical, Network
from boonta.podracers import anakin
from boonta.utils import Timestep, Transition, mesh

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
        return Space((1,), jnp.float32, 0.0, 1.0)

    def action_space(self):
        return Space((), jnp.int32, 0, 2)

    def timestep(self, action, reward, done):
        flags = jnp.broadcast_to(done, (self.num_envs, 2))
        return Timestep(
            obs=jnp.zeros((self.num_envs, 1), jnp.float32),
            action=action,
            reward=reward,
            terminated=flags,
            truncated=jnp.zeros_like(flags),
        )

    def init(self, key):
        zeros = jnp.zeros((self.num_envs, 2))
        return RockPaperScissorsState(jnp.int32(0)), self.timestep(
            zeros.astype(jnp.int32), zeros, True
        )

    def step(self, key, state, action):
        margin = BEATS[action[:, 0], action[:, 1]]
        reward = jnp.stack([margin, -margin], axis=-1)
        return state, self.timestep(action, reward, True)


class Conditioned(nn.Module):
    @nn.compact
    def __call__(self, obs, action=None, reward=None, done=None, **kwargs):
        x = jnp.concatenate([obs["observation"], obs["strategy"]], axis=-1)
        return nn.relu(nn.Dense(32)(nn.relu(nn.Dense(32)(x))))


NETWORK = Network(
    feature_extractor=Conditioned(),
    head=ActorCritic(actor=Categorical(nn.Dense(3)), critic=nn.Dense(1)),
)


def strategies(obs, params):
    batch, *_ = obs.shape
    return condition(obs, jnp.broadcast_to(params["strategy"], (batch, SIZE)))


def play(carry, params, joint, key, temperature):
    dist, _ = NETWORK.apply(
        params["params"], strategies(joint.obs, params), temperature=temperature
    )
    return carry, dist.sample(seed=key)


def initialize(key, joint):
    batch, *_ = joint.obs.shape
    obs = condition(joint.obs, jnp.zeros((batch, SIZE)))
    return NETWORK.init(key, obs, temperature=1.0), None


def rock(params):
    def bias(path, leaf):
        if leaf.shape == (3,):
            return jnp.array([8.0, 0.0, 0.0], leaf.dtype)
        if leaf.ndim == 2 and leaf.shape[-1] == 3:
            return jnp.zeros_like(leaf)
        return leaf

    return jax.tree_util.tree_map_with_path(bias, params)


def build(num_envs=128, groups=16, devices=1, **kwargs):
    jax.set_mesh(mesh(devices))
    algorithm = PPO(
        cfg=PPOConfig(
            num_minibatches=4,
            update_epochs=4,
            clip_coefficient=0.2,
            clip_value_loss=True,
            entropy_coefficient=0.01,
            value_coefficient=0.5,
            gamma=0.99,
            gae_lambda=0.95,
        ),
        network=NETWORK,
        optimizer=optax.adam(3e-3),
    )
    population, environment, pit, lap = neupl.make(
        algorithm,
        RockPaperScissors(num_envs),
        play=play,
        initialize=initialize,
        size=SIZE,
        groups=groups,
        **kwargs,
    )
    config = anakin.AnakinConfig(rollout_length=4)
    return anakin.Anakin(config, population, environment, pit=pit, lap=lap)


def policy(state, index):
    obs = condition(jnp.zeros((1, 1)), state.pit_state.strategies[index][None])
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
    strategies = np.asarray(PSRONash(iterations=3000)(payoffs))
    np.testing.assert_allclose(strategies[0], 0.0)
    np.testing.assert_allclose(strategies[1], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(strategies[2], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(strategies[3], [1 / 3, 1 / 3, 1 / 3, 0.0], atol=0.02)
    assert np.allclose(np.triu(strategies), 0.0)


def test_fictitious_play_responds_to_the_uniform_mixture_before_it():
    strategies = np.asarray(FictitiousPlay()(jnp.zeros((SIZE, SIZE))))
    np.testing.assert_allclose(strategies[0], 0.0)
    np.testing.assert_allclose(strategies[3], [1 / 3, 1 / 3, 1 / 3, 0.0])
    assert np.allclose(np.triu(strategies), 0.0)


def test_neural_population_conditions_each_interleaved_group_on_its_strategy():
    population = NeuralPopulation(None, size=3, groups=2)
    strategy = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    timestep = Timestep(
        obs=jnp.zeros((5, 4, 1)),
        terminated=jnp.zeros((5, 4), bool),
        truncated=jnp.zeros((5, 4), bool),
    )
    obs = population.conditioned(strategy, timestep).obs
    assert obs["observation"].shape == (5, 4, 1)
    np.testing.assert_allclose(obs["strategy"][2], strategy[jnp.array([0, 1, 0, 1])])


def test_record_discards_interrupted_episodes_and_keeps_payoffs_antisymmetric():
    podracer = build(num_envs=8, groups=2)
    pit = podracer.init(jax.random.key(0)).pit_state.replace(
        members=jnp.array([1, 2], jnp.int32),
        opponents=jnp.array([0, 1], jnp.int32),
        episode_returns=jnp.zeros((4, 2)),
    )
    pit = pit.assign(jnp.array([1, 3], jnp.int32), jnp.array([0, 1], jnp.int32))
    rewards = jnp.ones((2, 8))
    dones = jnp.ones((2, 8), bool)
    pit, scores, counts = pit.record(rewards, dones, window=100.0)
    np.testing.assert_allclose(counts, [8.0, 4.0])
    np.testing.assert_allclose(scores, [8.0, 4.0])
    assert float(pit.outcomes[1, 0]) == pytest.approx(1.0)
    assert float(pit.outcomes[3, 1]) == pytest.approx(1.0)
    np.testing.assert_allclose(pit.payoffs, -pit.payoffs.T)
    assert float(pit.payoffs[0, 1]) == pytest.approx(-1.0)


def test_a_policy_whose_strategy_moves_forgets_its_games():
    podracer = build(num_envs=8, groups=2, solve_interval=1)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state
    played = jnp.ones((SIZE, SIZE))
    pit = pit.replace(num_games=played, strategies=pit.strategies.at[2].set(0.0))
    transitions = Transition(
        second=Timestep(
            obs=jnp.zeros((1, 8, 1)),
            reward=jnp.zeros((1, 8)),
            terminated=jnp.zeros((1, 8), bool),
            truncated=jnp.zeros((1, 8), bool),
        )
    )
    pit = podracer.pit.update(pit, jax.random.key(1), transitions, None)
    moved = np.zeros(SIZE, bool)
    moved[2] = True
    np.testing.assert_array_equal(
        np.asarray(pit.num_games) == 0, moved[:, None] | moved[None, :]
    )


def test_learners_never_play_the_sink_and_only_face_earlier_policies():
    podracer = build(num_envs=64, groups=16)
    state = podracer.init(jax.random.key(0))
    for seed in range(1, 4):
        state, _ = podracer.train(state, jax.random.key(seed), 2)
        members = np.asarray(state.pit_state.members)
        opponents = np.asarray(state.pit_state.opponents)
        assert (members > 0).all()
        assert (opponents < members).all()
    np.testing.assert_allclose(
        state.algorithm_state.strategies, state.pit_state.strategies
    )


def test_the_population_learns_the_rock_paper_scissors_cycle_from_a_rock_sink():
    template = initialize(jax.random.key(0), Timestep(obs=jnp.zeros((1, 1))))[0]
    podracer = build(
        num_envs=256,
        groups=32,
        sink="rock",
        load=lambda _: rock(template),
        solve_interval=5,
    )
    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 150)
    assert policy(state, 1)[PAPER] > 0.8
    assert policy(state, 2)[SCISSORS] > 0.8
    np.testing.assert_allclose(state.pit_state.strategies[1], [1.0, 0.0, 0.0, 0.0])
    assert float(state.pit_state.strategies[2, PAPER]) > 0.9


def test_neupl_runs_sharded_across_devices():
    podracer = build(num_envs=64, groups=8, devices=2)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3)
    assert np.isfinite(np.asarray(state.pit_state.outcomes)).all()


def test_neupl_config_instantiates_the_curriculum():
    config = OmegaConf.load(
        Path(__file__).parents[1] / "hangar/config/curriculum/neupl.yaml"
    )
    make = instantiate(config)
    assert make.func is neupl.make
    assert isinstance(make.keywords["solver"], PSRONash)
