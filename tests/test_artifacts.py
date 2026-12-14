from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import zoo
from dummies import corridor
from flax import struct

from boonta import Timestep
from boonta.algorithms.wrappers import Magnet, Versus
from boonta.algorithms.wrappers.neural_population import NeuralPopulation
from boonta.algorithms.wrappers.population import Population
from boonta.artifacts import Checkpoint, Transcript, TrueSkill, Video
from boonta.artifacts.trueskill import Agent
from boonta.environments.dune_sea.connectx import ConnectX, Negamax, Uniform
from boonta.environments.wrappers import (
    RecordEpisodeStatistics,
    TransformReward,
    Vectorize,
)
from boonta.podracers import anakin
from boonta.utils import mesh

NUM_ENVS = 8


def test_the_checkpointer_saves_exactly_the_fields_it_names():
    state = SimpleNamespace(algorithm_state="learned", environment_state="played")

    default = Checkpoint()(None, None, state, {})
    both = Checkpoint(fields=["algorithm_state", "environment_state"])(
        None, None, state, {}
    )

    assert default.data == {"algorithm_state": "learned"}
    assert both.data == {"algorithm_state": "learned", "environment_state": "played"}


def test_the_checkpointer_scores_by_mean_episode_return_unless_told_otherwise():
    state = SimpleNamespace(algorithm_state="learned")
    logs = {
        "episode_statistics/episode_return": np.array([1.0, np.nan, 5.0]),
        "bonus": [7.0],
    }

    assert Checkpoint()(None, None, state, logs).score == 3.0
    assert (
        Checkpoint(score=lambda logs: logs["bonus"])(None, None, state, logs).score
        == 7.0
    )
    assert Checkpoint()(None, None, state, {}).score == float("-inf")
    assert Checkpoint()(None, None, state, {"loss": [1.0]}).score == float("-inf")


@struct.dataclass
class Count:
    step: jax.Array


def race(step, environment):
    algorithm = SimpleNamespace(
        step=step, init=lambda key, timestep: (Count(jnp.array(0)), None)
    )
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(algorithm, environment, rollout_length=1)
    return podracer, podracer.init(jax.random.key(1))


def test_the_render_artifact_plays_and_draws_the_first_environment():
    from boonta.environments import gymnax

    environment = zoo.wrap(gymnax.make("Breakout-MinAtar"), NUM_ENVS)
    environment.time_limit = lambda: 15
    space = environment.action_space()
    num_actions = space.num_actions

    def step(state, carry, key, timestep, temperature=1.0):
        action = jax.random.randint(key, (NUM_ENVS,), 0, num_actions, space.dtype)
        return state, carry, action, {}

    podracer, state = race(step, environment)
    video = Video()(jax.random.key(0), podracer, state, {})

    frames, _, _, channels = video.data.shape
    assert 1 < frames <= 16 and channels == 3
    assert len(np.unique(video.data.reshape(frames, -1), axis=0)) > 1


def test_the_render_artifact_stops_when_the_first_episode_ends():
    environment = zoo.wrap(corridor(), NUM_ENVS)
    environment.time_limit = lambda: 12
    environment.render = lambda state: np.zeros((1, 1, 3))

    def step(state, carry, key, timestep, temperature=1.0):
        return state, carry, timestep.obs.argmax(-1) % 2, {}

    podracer, state = race(step, environment)
    video = Video()(jax.random.key(0), podracer, state, {})

    frames, *_ = video.data.shape
    assert frames == corridor().shortest


def test_the_transcript_artifact_plays_its_own_episode_and_decodes_each_environment(
    monkeypatch,
):
    class Tokenizer:
        def decode(self, tokens):
            return " ".join(map(str, tokens))

    monkeypatch.setattr(
        "boonta.artifacts.transcript.load_tokenizer", lambda repo_id: Tokenizer()
    )
    environment = zoo.wrap(corridor(), NUM_ENVS)
    environment.time_limit = lambda: 3

    def step(state, carry, key, timestep, temperature=1.0):
        return state, carry, jnp.arange(NUM_ENVS, dtype=jnp.int32) % 2, {}

    podracer, state = race(step, environment)
    text = Transcript("repo", num_examples=3)(jax.random.key(0), podracer, state, {})

    assert text.data == "0: 0 0 0 0\n\n1: 1 1 1 1\n\n2: 0 0 0 0"


def test_an_artifact_seed_can_be_built_from_a_step_count_beyond_32_bits():
    key = jax.random.key(0)
    step = 4_303_355_904

    folded = jax.random.fold_in(key, step & 0xFFFFFFFF)

    assert folded.shape == key.shape


@pytest.mark.parametrize(
    "learner, opponent, low, high",
    [
        (Uniform(), Uniform(), 0.35, 0.65),
        (Negamax(depth=2), Uniform(), 0.9, 1.0),
        (Uniform(), Negamax(depth=2), 0.0, 0.1),
    ],
)
def test_trueskill_scores_every_game_from_the_players_seat(
    learner, opponent, low, high
):
    skill = TrueSkill(opponents={"rival": opponent})
    podracer = SimpleNamespace(algorithm=learner, environment=Vectorize(ConnectX(), 64))
    score, imbalance = skill.match(
        podracer.environment, Agent(learner), Agent(opponent)
    )(None, None, jax.random.key(0))
    assert low <= float(score.mean()) <= high
    assert float(imbalance) <= 0.0

    metrics = skill(
        jax.random.key(0), podracer, SimpleNamespace(algorithm_state=None), {}
    )
    assert set(metrics.data) == {
        "trueskill/score/rival",
        "trueskill/rating",
        "trueskill/mu",
        "trueskill/sigma",
        "trueskill/rival",
    }


def test_trueskill_refuses_a_game_whose_rewards_are_not_zero_sum():
    skill = TrueSkill(opponents={"rival": Uniform()})
    environment = Vectorize(TransformReward(ConnectX(), lambda reward: reward + 1.0), 8)
    podracer = SimpleNamespace(algorithm=Uniform(), environment=environment)
    with pytest.raises(ValueError, match="zero-sum"):
        skill(jax.random.key(0), podracer, SimpleNamespace(algorithm_state=None), {})


def test_trueskill_expands_stacked_wrapped_learners():
    @struct.dataclass
    class DummyState:
        step: jax.Array
        params: jax.Array

    class DummyAlgorithm:
        def init(self, key, timestep):
            return DummyState(step=jnp.int32(0), params=jnp.zeros((1,))), None

        def step(self, state, carry, key, timestep, temperature=1.0):
            mask = timestep.obs["mask"]
            action = jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf))
            return state, carry, action, {}

    environment = RecordEpisodeStatistics(Vectorize(ConnectX(), 16))
    _, timestep = environment.init(jax.random.key(0))

    for stacked in (
        Versus(Population(Magnet(DummyAlgorithm()), count=2), Uniform()),
        Versus(Magnet(Population(DummyAlgorithm(), count=2)), Uniform()),
    ):
        state, _ = stacked.init(jax.random.key(0), timestep)
        skill = TrueSkill(opponents={"rival": Uniform()})
        podracer = SimpleNamespace(algorithm=stacked, environment=environment)
        metrics = skill(
            jax.random.key(1), podracer, SimpleNamespace(algorithm_state=state), {}
        )
        assert "trueskill/learner/member:0" in metrics.data
        assert "trueskill/learner/member:1" in metrics.data
        assert "trueskill/score/learner/member:0/rival" in metrics.data
        assert "trueskill/score/learner/member:1/rival" in metrics.data

    for stacked in (
        Versus(NeuralPopulation(Magnet(DummyAlgorithm()), size=3, groups=2), Uniform()),
        Versus(Magnet(NeuralPopulation(DummyAlgorithm(), size=3, groups=2)), Uniform()),
    ):
        state, _ = stacked.init(jax.random.key(0), timestep)
        skill = TrueSkill(opponents={"rival": Uniform()})
        podracer = SimpleNamespace(algorithm=stacked, environment=environment)
        metrics = skill(
            jax.random.key(1), podracer, SimpleNamespace(algorithm_state=state), {}
        )
        assert "trueskill/learner/policy:1" in metrics.data
        assert "trueskill/learner/policy:2" in metrics.data


def test_trueskill_joins_vector_actions_across_seats():
    class VectorDuel:
        num_agents = 2
        num_envs = 8

        def time_limit(self):
            return 1

        def init(self, key):
            return None, Timestep(
                obs=jnp.zeros((self.num_envs, 2, 1)),
                reward=jnp.zeros((self.num_envs, 2)),
                terminated=jnp.ones((self.num_envs, 2), bool),
                truncated=jnp.zeros((self.num_envs, 2), bool),
            )

        def step(self, key, state, action):
            diff = jnp.sign(action[:, 0].sum(axis=-1) - action[:, 1].sum(axis=-1))
            reward = jnp.stack([diff, -diff], axis=-1)
            return None, Timestep(
                obs=jnp.zeros((self.num_envs, 2, 1)),
                reward=reward,
                terminated=jnp.ones((self.num_envs, 2), bool),
                truncated=jnp.zeros((self.num_envs, 2), bool),
            )

        def close(self, state):
            pass

    class Constant:
        def __init__(self, value):
            self.value = value

        def init(self, key, timestep):
            return None, None

        def step(self, state, carry, key, timestep, temperature=1.0):
            batch, *_ = timestep.terminated.shape
            return state, carry, jnp.full((batch, 3), self.value), {}

    skill = TrueSkill(opponents={"weak": Constant(0.0)})
    scores, imbalance = skill.match(
        VectorDuel(), Agent(Constant(1.0)), Agent(Constant(0.0))
    )(None, None, jax.random.key(0))
    np.testing.assert_array_equal(scores, jnp.ones((8,)))
    assert float(imbalance) <= 0.0
