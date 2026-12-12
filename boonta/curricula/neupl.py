from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers.neural_population import NeuralPopulation
from boonta.environments.wrappers import Opponent, OpponentState
from boonta.environments.wrappers.opponent import first, stack
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition
from boonta.utils.typing import Environment


def nash(payoffs: Array, support: Array, iterations: int) -> Array:
    uniform = support / jnp.maximum(support.sum(), 1.0)

    def play(counts, _):
        strategy = jnp.where(counts.sum() > 0, counts / jnp.maximum(counts.sum(), 1.0), uniform)
        gains = jnp.where(support, payoffs @ strategy, -jnp.inf)
        return counts.at[jnp.argmax(gains)].add(1.0), None

    counts, _ = jax.lax.scan(play, jnp.zeros_like(uniform), None, length=iterations)
    return jnp.where(support, counts / iterations, 0.0)


def lower(size: int) -> Array:
    return jnp.tril(jnp.ones((size, size), jnp.float32), k=-1)


@dataclass
class FictitiousPlay:
    def __call__(self, payoffs: Array) -> Array:
        size, _ = payoffs.shape
        support = lower(size)
        return support / jnp.maximum(support.sum(axis=1, keepdims=True), 1.0)


@dataclass
class PSRONash:
    iterations: int = 1000

    def __call__(self, payoffs: Array) -> Array:
        size, _ = payoffs.shape
        return jax.vmap(nash, in_axes=(None, 0, None))(
            payoffs, lower(size), self.iterations
        )


@struct.dataclass(frozen=True)
class NeuPLState:
    sink: PyTree
    outcomes: Array
    num_games: Array
    strategies: Array
    members: Array
    opponents: Array
    iteration: Array
    episode_returns: Array = struct.field(metadata={"partition_spec": P("data")})

    @property
    def payoffs(self) -> Array:
        weighted = self.num_games * self.outcomes
        total = self.num_games + self.num_games.T
        return (weighted - weighted.T) / jnp.maximum(total, 1.0)

    def record(
        self, rewards: Array, dones: Array, window: float
    ) -> tuple["NeuPLState", Array, Array]:
        size, _ = self.outcomes.shape
        lane_width, groups = self.episode_returns.shape
        num_steps, *_ = rewards.shape
        shape = (num_steps, lane_width, groups)

        def accumulate(total_return, step):
            reward, done = step
            total_return = total_return + reward
            return jnp.where(done, 0.0, total_return), jnp.where(
                done, total_return, jnp.nan
            )

        episode_returns, completed = jax.lax.scan(
            accumulate,
            self.episode_returns,
            (rewards.reshape(shape), dones.reshape(shape)),
        )
        scores = jnp.nansum(completed, axis=(0, 1))
        counts = jnp.isfinite(completed).sum(axis=(0, 1)).astype(jnp.float32)

        pairs = (self.members, self.opponents)
        score_sum = jnp.zeros((size, size), jnp.float32).at[pairs].add(scores)
        num_episodes = jnp.zeros((size, size), jnp.float32).at[pairs].add(counts)
        num_games = jnp.minimum(self.num_games + num_episodes, window)
        step_size = jnp.minimum(num_episodes / jnp.maximum(num_games, 1e-8), 1.0)
        batch_outcomes = score_sum / jnp.maximum(num_episodes, 1.0)
        state = self.replace(
            outcomes=self.outcomes + step_size * (batch_outcomes - self.outcomes),
            num_games=num_games,
            episode_returns=episode_returns,
        )
        return state, scores, counts

    def assign(self, members: Array, opponents: Array) -> "NeuPLState":
        changed = (members != self.members) | (opponents != self.opponents)
        return self.replace(
            members=members,
            opponents=opponents,
            episode_returns=jnp.where(changed[None, :], jnp.nan, self.episode_returns),
        )


@dataclass
class NeuPL(Pit):
    population: NeuralPopulation
    opponent: Opponent
    solver: Callable[[Array], Array] = field(default_factory=PSRONash)
    sink: PyTree | None = None
    exploration_probability: float = 0.1
    match_interval: int = 1
    solve_interval: int = 10
    window: float = 50.0
    tolerance: float = 0.05

    @property
    def size(self) -> int:
        return self.population.size

    @property
    def groups(self) -> int:
        return self.population.groups

    def __post_init__(self):
        if self.size < 2:
            raise ValueError(f"size ({self.size}) must hold the sink and one policy")
        if self.match_interval < 1 or self.solve_interval < 1:
            raise ValueError("match_interval and solve_interval must be >= 1")
        if not 0.0 <= self.exploration_probability <= 1.0:
            raise ValueError(
                f"exploration_probability ({self.exploration_probability}) must be in [0, 1]"
            )

    def distinct(self, strategies: Array) -> Array:
        gaps = jnp.abs(strategies[:, None] - strategies[None]).sum(axis=-1)
        multiplicity = (gaps <= self.tolerance).sum(axis=1)
        return jnp.where(jnp.arange(self.size) > 0, 1.0 / multiplicity, 0.0)

    def sample(self, key: Key, strategies: Array) -> tuple[Array, Array]:
        member_key, opponent_key = jax.random.split(key)
        members = jax.random.categorical(
            member_key, jnp.log(self.distinct(strategies)), shape=(self.groups,)
        )
        support = lower(self.size)[members]
        uniform = support / support.sum(axis=1, keepdims=True)
        probability = self.exploration_probability
        probs = (1.0 - probability) * strategies[members] + probability * uniform
        opponents = jax.random.categorical(opponent_key, jnp.log(probs), axis=-1)
        return members.astype(jnp.int32), opponents.astype(jnp.int32)

    def init(self, key: Key, state) -> NeuPLState:
        num_envs, *_ = state.timestep.terminated.shape
        if num_envs % self.groups != 0:
            raise ValueError(
                f"num_envs ({num_envs}) must be divisible by groups ({self.groups})"
            )
        params = state.algorithm_state.params
        sink = params if self.sink is None else self.sink
        strategies = self.solver(jnp.zeros((self.size, self.size), jnp.float32))
        members, opponents = self.sample(key, strategies)
        return NeuPLState(
            sink=jax.tree.map(
                lambda leaf, value: jnp.asarray(value, leaf.dtype), params, sink
            ),
            outcomes=jnp.zeros((self.size, self.size), jnp.float32),
            num_games=jnp.zeros((self.size, self.size), jnp.float32),
            strategies=strategies,
            members=members,
            opponents=opponents,
            iteration=jnp.int32(0),
            episode_returns=jnp.zeros((num_envs // self.groups, self.groups), jnp.float32),
        )

    def update(
        self, state: NeuPLState, key: Key, transitions: Transition, algorithm_state
    ) -> NeuPLState:
        state, scores, counts = state.record(
            transitions.second.reward, transitions.second.done, self.window
        )
        solve = jnp.mod(state.iteration + 1, self.solve_interval) == 0
        strategies = jnp.where(solve, self.solver(state.payoffs), state.strategies)
        moved = jnp.abs(strategies - state.strategies).sum(axis=1) > self.tolerance
        state = state.replace(
            num_games=jnp.where(moved[:, None] | moved[None, :], 0.0, state.num_games)
        )
        rematch = jnp.mod(state.iteration + 1, self.match_interval) == 0
        members, opponents = self.sample(key, strategies)
        state = state.replace(strategies=strategies).assign(
            jnp.where(rematch, members, state.members),
            jnp.where(rematch, opponents, state.opponents),
        )

        num_episodes = counts.sum()
        payoffs = jnp.sum(strategies * state.payoffs, axis=1)
        metrics = {
            "neupl/num_policies": 1.0 + self.distinct(strategies).sum(),
            "neupl/num_episodes": num_episodes,
            "neupl/payoff": jnp.where(
                num_episodes > 0.0, scores.sum() / jnp.maximum(num_episodes, 1.0), jnp.nan
            ),
        }
        for index in range(1, self.size):
            metrics[f"policy_{index}/payoff"] = payoffs[index]
        lox.log(metrics)

        return state.replace(iteration=state.iteration + 1)

    def __call__(self, key, state):
        pit_state: NeuPLState = state.pit_state
        algorithm_state = state.algorithm_state.replace(
            strategies=pit_state.strategies, members=pit_state.members
        )
        plays_sink = pit_state.opponents == 0
        params = jax.tree.map(
            lambda sink, trained: jnp.where(
                plays_sink.reshape(-1, *(1,) * jnp.ndim(trained)), sink, trained
            ),
            pit_state.sink,
            algorithm_state.params,
        )
        opponents = {
            "params": params,
            "strategy": pit_state.strategies[pit_state.opponents],
        }
        environment_state = jax.tree.map(
            lambda node: (
                self.opponent.update(node, key, opponents=opponents)
                if isinstance(node, OpponentState)
                else node
            ),
            state.environment_state,
            is_leaf=lambda node: isinstance(node, OpponentState),
        )
        return state.replace(
            algorithm_state=algorithm_state, environment_state=environment_state
        )


def make(
    algorithm: Algorithm,
    environment: Environment,
    play,
    initialize,
    size: int = 8,
    groups: int = 16,
    solver: Callable[[Array], Array] | None = None,
    sink=None,
    load=lambda checkpoint: checkpoint,
    exploration_probability: float = 0.1,
    match_interval: int = 1,
    solve_interval: int = 10,
    window: float = 50.0,
    tolerance: float = 0.05,
    seat=first,
    join=stack,
    narrow=None,
    temperature: float = 1.0,
) -> tuple[NeuralPopulation, Environment, NeuPL, Lap]:
    population = NeuralPopulation(algorithm, size=size, groups=groups)

    def initialize_rival(key: Key, joint) -> tuple[PyTree, PyTree]:
        params, carry = initialize(key, joint)
        return {"params": params, "strategy": jnp.zeros((size,), jnp.float32)}, carry

    environment = Opponent(
        environment,
        play,
        initialize_rival,
        groups=groups,
        seat=seat,
        join=join,
        temperature=temperature,
        narrow=narrow,
    )
    pit = NeuPL(
        population=population,
        opponent=environment,
        solver=solver or PSRONash(),
        sink=None if sink is None else load(sink),
        exploration_probability=exploration_probability,
        match_interval=match_interval,
        solve_interval=solve_interval,
        window=window,
        tolerance=tolerance,
    )
    return population, environment, pit, Lap()
