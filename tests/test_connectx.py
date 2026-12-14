from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from boonta.algorithms.wrappers import Magnet, Versus
from boonta.algorithms.wrappers.neural_population import NeuralPopulation
from boonta.algorithms.wrappers.population import Population
from boonta.artisans import TrueSkill
from boonta.artisans.trueskill import Agent
from boonta.environments.dune_sea.connectx import ConnectX, ConnectXState, Negamax, Uniform
from boonta.environments.wrappers import (
    RecordEpisodeStatistics,
    TransformReward,
    Vectorize,
)
from boonta.utils import Timestep


def lines(board, piece, inarow):
    rows, columns = board.shape
    for row in range(rows):
        for column in range(columns):
            for down, across in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [
                    (row + distance * down, column + distance * across)
                    for distance in range(inarow)
                ]
                if all(0 <= r < rows and 0 <= c < columns and board[r, c] == piece for r, c in cells):
                    return True
    return False


def reference(board, mover, column, inarow):
    board = board.copy()
    sign = np.where(np.arange(2) == mover, 1.0, -1.0)
    if board[0, column] != 0:
        return board, -sign, True, "illegal"
    rows, *_ = board.shape
    row = max(r for r in range(rows) if board[r, column] == 0)
    board[row, column] = mover + 1
    if lines(board, mover + 1, inarow):
        return board, sign, True, "win"
    full = bool(np.all(board != 0))
    return board, np.zeros(2), full, "draw" if full else "playing"


@pytest.mark.parametrize("rows, columns, inarow", [(6, 7, 4), (5, 5, 3)])
def test_random_games_follow_the_reference_rules(rows, columns, inarow):
    environment = ConnectX(rows, columns, inarow)
    step = jax.jit(environment.step)
    generator = np.random.default_rng(0)
    endings = []

    for game in range(60):
        state, timestep = environment.init(jax.random.key(game))
        board, done = np.zeros((rows, columns), np.int8), False
        while not done:
            mover = int(state.mover)
            column = int(generator.integers(columns))
            action = jnp.array([column, columns - 1 - column], jnp.int32)
            if mover == 1:
                action = action[::-1]
            board, reward, done, outcome = reference(board, mover, column, inarow)
            state, timestep = step(jax.random.key(0), state, action)

            np.testing.assert_array_equal(state.board, board)
            np.testing.assert_array_equal(timestep.reward, reward)
            np.testing.assert_array_equal(timestep.terminated, [done, done])
        endings.append(outcome)

    assert endings.count("win") > 10


def test_an_illegal_move_loses_for_the_mover():
    environment = ConnectX()
    state = ConnectXState(board=jnp.zeros((6, 7), jnp.int8).at[:, 3].set(jnp.array([1, 2, 1, 2, 1, 2], jnp.int8)), mover=jnp.int32(1))
    state, timestep = environment.step(jax.random.key(0), state, jnp.array([0, 3]))
    np.testing.assert_array_equal(timestep.reward, [1.0, -1.0])
    assert bool(timestep.terminated.all())


def test_a_full_board_without_a_line_is_a_draw():
    pattern = np.array(
        [
            [1, 1, 2, 2, 1, 1, 0],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
        ],
        np.int8,
    )
    filled = pattern.copy()
    filled[0, 6] = 2
    assert not lines(filled, 1, 4) and not lines(filled, 2, 4)

    environment = ConnectX()
    state = ConnectXState(board=jnp.asarray(pattern), mover=jnp.int32(1))
    state, timestep = environment.step(jax.random.key(0), state, jnp.array([0, 6]))
    np.testing.assert_array_equal(timestep.reward, [0.0, 0.0])
    assert bool(timestep.terminated.all())


def test_either_seat_can_move_first_and_each_sees_its_own_pieces_first():
    environment = ConnectX()
    movers = {int(environment.init(jax.random.key(seed))[0].mover) for seed in range(32)}
    assert movers == {0, 1}

    state, timestep = environment.init(jax.random.key(0))
    np.testing.assert_array_equal(timestep.terminated, [True, True])
    mover = int(state.mover)
    state, timestep = environment.step(jax.random.key(1), state, jnp.array([2, 2]))
    board = np.asarray(timestep.obs["board"])
    assert board[mover, 5, 2, 0] == 1 and board[1 - mover, 5, 2, 1] == 1
    assert board[1 - mover, :, :, 2].all() and not board[mover, :, :, 2].any()


def test_the_mover_may_play_every_open_column_and_the_waiting_seat_only_passes():
    environment = ConnectX()
    board = jnp.zeros((6, 7), jnp.int8).at[:, 3].set(jnp.array([1, 2, 1, 2, 1, 2], jnp.int8))
    state = ConnectXState(board=board, mover=jnp.int32(1))
    mask = np.asarray(environment.observe(state)["mask"])
    np.testing.assert_array_equal(mask[1], [True, True, True, False, True, True, True])
    np.testing.assert_array_equal(mask[0], [True, False, False, False, False, False, False])


def test_a_learner_plays_a_rival_across_a_batch_of_games():
    def play(carry, params, view, key, temperature):
        count, *_ = view.obs["board"].shape
        return carry, jax.random.randint(key, (count,), 0, 7)

    def initialize(key, view):
        count, *_ = view.obs["board"].shape
        return jnp.zeros(1), jnp.zeros(count)

    class Constant:
        def init(self, key, timestep):
            return SimpleNamespace(step=jnp.int32(0), replace=lambda **k: SimpleNamespace(step=k["step"])), None

        def step(self, state, carry, key, timestep, temperature=1.0):
            count, *_ = timestep.obs["board"].shape
            return state, carry, jnp.full((count,), 3, jnp.int32), {}

    environment = Vectorize(ConnectX(), 16)
    algorithm = Versus(Constant(), play, initialize)
    env_state, timestep = environment.init(jax.random.key(0))
    alg_state, carry = algorithm.init(jax.random.key(0), timestep)
    assert timestep.reward.shape == (16, 2) and timestep.obs["board"].shape == (16, 2, 6, 7, 3)

    step = jax.jit(environment.step)
    for index in range(20):
        alg_state, carry, action, _ = algorithm.step(alg_state, carry, jax.random.key(index), timestep)
        env_state, timestep = step(jax.random.key(index), env_state, action)
    assert bool(jnp.isfinite(timestep.reward).all())


def view(board, mover):
    environment = ConnectX()
    return environment.observe(ConnectXState(board=jnp.asarray(board, jnp.int8), mover=jnp.int32(mover)))


def test_negamax_takes_a_win_in_one():
    board = np.zeros((6, 7), np.int8)
    board[5, :3] = 1
    board[4, :3] = 2
    moves = {int(Negamax(depth=1).move(view(board, 0)['board'][0], jax.random.key(seed))) for seed in range(16)}
    assert moves == {3}


def test_negamax_blocks_a_win_in_one_only_when_it_looks_two_plies_ahead():
    board = np.zeros((6, 7), np.int8)
    board[5, :3] = 2
    board[5, 6] = 1
    board[4, 6] = 1
    shallow = {int(Negamax(depth=1).move(view(board, 0)['board'][0], jax.random.key(seed))) for seed in range(16)}
    deep = {int(Negamax(depth=2).move(view(board, 0)['board'][0], jax.random.key(seed))) for seed in range(16)}
    assert deep == {3} and len(shallow) > 1


@pytest.mark.parametrize(
    "learner, opponent, low, high",
    [(Uniform(), Uniform(), 0.35, 0.65), (Negamax(depth=2), Uniform(), 0.9, 1.0), (Uniform(), Negamax(depth=2), 0.0, 0.1)],
)
def test_trueskill_scores_every_game_from_the_players_seat(learner, opponent, low, high):
    skill = TrueSkill(opponents={"rival": opponent})
    podracer = SimpleNamespace(algorithm=learner, environment=Vectorize(ConnectX(), 64))
    score, imbalance = skill.match(podracer.environment, Agent(learner), Agent(opponent))(
        None, None, jax.random.key(0)
    )
    assert low <= float(score.mean()) <= high
    assert float(imbalance) <= 0.0

    metrics = skill.craft(jax.random.key(0), podracer, SimpleNamespace(algorithm_state=None), {})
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
        skill.craft(jax.random.key(0), podracer, SimpleNamespace(algorithm_state=None), {})


def test_trueskill_expands_stacked_wrapped_learners():
    from flax import struct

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

    def play(carry, params, view, key, temperature):
        mask = view.obs["mask"]
        return carry, jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf))

    def initialize(key, view):
        return jnp.zeros(1), None

    environment = RecordEpisodeStatistics(Vectorize(ConnectX(), 16))
    _, timestep = environment.init(jax.random.key(0))

    # Versus(Population(Magnet(...))) and Versus(Magnet(Population(...))) both expand to 2 members
    for stacked in (
        Versus(Population(Magnet(DummyAlgorithm()), count=2), play, initialize),
        Versus(Magnet(Population(DummyAlgorithm(), count=2)), play, initialize),
    ):
        state, _ = stacked.init(jax.random.key(0), timestep)
        skill = TrueSkill(opponents={"rival": Uniform()})
        podracer = SimpleNamespace(algorithm=stacked, environment=environment)
        metrics = skill.craft(jax.random.key(1), podracer, SimpleNamespace(algorithm_state=state), {})
        assert "trueskill/learner/member:0" in metrics.data
        assert "trueskill/learner/member:1" in metrics.data
        assert "trueskill/score/learner/member:0/rival" in metrics.data
        assert "trueskill/score/learner/member:1/rival" in metrics.data

    # Versus(NeuralPopulation(Magnet(...))) and Versus(Magnet(NeuralPopulation(...))) expand to policies 1..size-1
    for stacked in (
        Versus(NeuralPopulation(Magnet(DummyAlgorithm()), size=3, groups=2), play, initialize),
        Versus(Magnet(NeuralPopulation(DummyAlgorithm(), size=3, groups=2)), play, initialize),
    ):
        state, _ = stacked.init(jax.random.key(0), timestep)
        skill = TrueSkill(opponents={"rival": Uniform()})
        podracer = SimpleNamespace(algorithm=stacked, environment=environment)
        metrics = skill.craft(jax.random.key(1), podracer, SimpleNamespace(algorithm_state=state), {})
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
                action=jnp.zeros((self.num_envs, 2, 3)),
                reward=jnp.zeros((self.num_envs, 2)),
                terminated=jnp.ones((self.num_envs, 2), bool),
                truncated=jnp.zeros((self.num_envs, 2), bool),
            )

        def step(self, key, state, action):
            diff = jnp.sign(action[:, 0].sum(axis=-1) - action[:, 1].sum(axis=-1))
            reward = jnp.stack([diff, -diff], axis=-1)
            return None, Timestep(
                obs=jnp.zeros((self.num_envs, 2, 1)),
                action=action,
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
            batch = timestep.terminated.shape[0]
            return state, carry, jnp.full((batch, 3), self.value), {}

    skill = TrueSkill(opponents={"weak": Constant(0.0)})
    scores, imbalance = skill.match(VectorDuel(), Agent(Constant(1.0)), Agent(Constant(0.0)))(
        None, None, jax.random.key(0)
    )
    np.testing.assert_array_equal(scores, jnp.ones((8,)))
    assert float(imbalance) <= 0.0
