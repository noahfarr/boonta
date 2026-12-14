from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import lox
from flax import struct

from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers.neural_population import NeuralPopulation, condition
from boonta.algorithms.wrappers.versus import RivalState, Versus
from boonta.algorithms.wrappers.wrapper import Wrapper
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition
from boonta.utils.typing import Environment

MASKED = -1e9


def max_entropy_nash(
    payoffs: Array,
    support: Array,
    iterations: int,
    step_size: float,
    initial_temperature: float,
    final_temperature: float,
) -> Array:
    inside = support[:, None] * support[None, :] > 0
    scale = jnp.maximum(jnp.max(jnp.abs(jnp.where(inside, payoffs, 0.0))), 1e-8)
    payoffs = jnp.where(inside, payoffs, 0.0) / scale
    decay = (final_temperature / initial_temperature) ** (1.0 / max(iterations - 1, 1))

    def move(logits, strategy, temperature):
        logits = (1.0 - step_size * temperature) * logits + step_size * (payoffs @ strategy)
        return jnp.where(support > 0, logits, MASKED)

    def play(logits, step):
        temperature = initial_temperature * decay**step
        ahead = move(logits, jax.nn.softmax(logits), temperature)
        return move(logits, jax.nn.softmax(ahead), temperature), None

    logits, _ = jax.lax.scan(play, jnp.where(support > 0, 0.0, MASKED), jnp.arange(iterations))
    return jnp.where(support > 0, jax.nn.softmax(logits), 0.0)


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
    iterations: int = 2000
    step_size: float = 0.5
    initial_temperature: float = 1.0
    final_temperature: float = 1e-3

    def __call__(self, payoffs: Array) -> Array:
        size, _ = payoffs.shape
        return jax.vmap(max_entropy_nash, in_axes=(None, 0, None, None, None, None))(
            payoffs,
            lower(size),
            self.iterations,
            self.step_size,
            self.initial_temperature,
            self.final_temperature,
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
    evaluated: Array
    carry: PyTree

    @property
    def payoffs(self) -> Array:
        weighted = self.num_games * self.outcomes
        total = self.num_games + self.num_games.T
        return (weighted - weighted.T) / jnp.maximum(total, 1.0)

    def record(
        self,
        members: Array,
        opponents: Array,
        rewards: Array,
        dones: Array,
        window: float,
    ) -> tuple["NeuPLState", Array, Array]:
        size, _ = self.outcomes.shape
        (pairs,) = members.shape
        num_steps, num_envs = rewards.shape
        shape = (num_steps, num_envs // pairs, pairs)

        def accumulate(total_return, step):
            reward, done = step
            total_return = total_return + reward
            return jnp.where(done, 0.0, total_return), jnp.where(done, total_return, jnp.nan)

        _, completed = jax.lax.scan(
            accumulate,
            jnp.zeros(shape[1:], jnp.float32),
            (rewards.reshape(shape), dones.reshape(shape)),
        )
        scores = jnp.nansum(completed, axis=(0, 1))
        counts = jnp.isfinite(completed).sum(axis=(0, 1)).astype(jnp.float32)

        score_sum = jnp.zeros((size, size), jnp.float32).at[members, opponents].add(scores)
        num_episodes = jnp.zeros((size, size), jnp.float32).at[members, opponents].add(counts)
        num_games = jnp.minimum(self.num_games + num_episodes, window)
        step_size = jnp.minimum(num_episodes / jnp.maximum(num_games, 1e-8), 1.0)
        batch_outcomes = score_sum / jnp.maximum(num_episodes, 1.0)
        state = self.replace(
            outcomes=self.outcomes + step_size * (batch_outcomes - self.outcomes),
            num_games=num_games,
        )
        return state, scores, counts


@dataclass
class NeuPL(Pit):
    population: NeuralPopulation
    versus: Versus
    environment: Environment
    solver: Callable[[Array], Array] = field(default_factory=PSRONash)
    sink: PyTree | None = None
    match_interval: int = 1
    solve_interval: int = 10
    evaluation_steps: int = 64
    window: float = 50.0
    tolerance: float = 0.05
    temperature: float = 1.0

    @property
    def size(self) -> int:
        return self.population.size

    @property
    def groups(self) -> int:
        return self.population.groups

    def __post_init__(self):
        if self.size < 2:
            raise ValueError(f"size ({self.size}) must hold the sink and one policy")
        if min(self.match_interval, self.solve_interval, self.evaluation_steps) < 1:
            raise ValueError("match_interval, solve_interval and evaluation_steps must be >= 1")

    def distinct(self, strategies: Array) -> Array:
        gaps = jnp.abs(strategies[:, None] - strategies[None]).sum(axis=-1)
        multiplicity = (gaps <= self.tolerance).sum(axis=1)
        return jnp.where(jnp.arange(self.size) > 0, 1.0 / multiplicity, 0.0)

    def sample(self, key: Key, strategies: Array) -> tuple[Array, Array]:
        member_key, opponent_key = jax.random.split(key)
        members = jax.random.categorical(
            member_key, jnp.log(self.distinct(strategies)), shape=(self.groups,)
        )
        opponents = jax.random.categorical(
            opponent_key, jnp.log(strategies[members]), axis=-1
        )
        return members.astype(jnp.int32), opponents.astype(jnp.int32)

    def rivals(
        self, sink: PyTree, params: PyTree, strategies: Array, members: Array, opponents: Array
    ) -> PyTree:
        plays_sink = opponents == 0
        return {
            "params": jax.tree.map(
                lambda sink, trained: jnp.where(
                    plays_sink.reshape(-1, *(1,) * jnp.ndim(trained)), sink, trained
                ),
                sink,
                params,
            ),
            "strategy": strategies[opponents],
            "opponent": strategies[members],
        }

    def init(self, key: Key, state) -> NeuPLState:
        num_envs, *_ = state.timestep.terminated.shape
        if num_envs % self.groups != 0:
            raise ValueError(
                f"num_envs ({num_envs}) must be divisible by groups ({self.groups})"
            )
        sample_key, carry_key = jax.random.split(key)
        params = state.algorithm_state.params
        sink = params if self.sink is None else self.sink
        strategies = self.solver(jnp.zeros((self.size, self.size), jnp.float32))
        members, opponents = self.sample(sample_key, strategies)
        _, carry = self.versus.init(carry_key, state.timestep)
        return NeuPLState(
            sink=jax.tree.map(lambda leaf, value: jnp.asarray(value, leaf.dtype), params, sink),
            outcomes=jnp.zeros((self.size, self.size), jnp.float32),
            num_games=jnp.zeros((self.size, self.size), jnp.float32),
            strategies=strategies,
            members=members,
            opponents=opponents,
            iteration=jnp.int32(0),
            evaluated=jnp.zeros((), state.step.dtype),
            carry=carry,
        )

    def evaluate(
        self, state: NeuPLState, key: Key, algorithm_state
    ) -> tuple[NeuPLState, Array, Array]:
        member_key, opponent_key, init_key, update_key, play_key = jax.random.split(key, 5)
        members = jax.random.randint(member_key, (self.groups,), 1, self.size)
        opponents = jax.random.randint(opponent_key, (self.groups,), 0, self.size - 1)
        opponents = jnp.where(opponents >= members, opponents + 1, opponents)
        env_state, timestep = self.environment.init(init_key)
        rivals = self.rivals(
            state.sink, algorithm_state.params, state.strategies, members, opponents
        )
        population = algorithm_state.algorithm_state.replace(
            strategies=state.strategies, members=members, opponents=opponents
        )
        eval_state, eval_carry = self.versus.seat_rivals(
            algorithm_state.replace(algorithm_state=population),
            state.carry,
            update_key,
            timestep,
            rivals,
        )

        def play(carry, key):
            env_state, timestep, rnn = carry
            act_key, env_key = jax.random.split(key)
            _, rnn, action, _ = self.versus.step(
                eval_state, rnn, act_key, timestep, self.temperature
            )
            env_state, timestep = self.environment.step(env_key, env_state, action)
            view = timestep.seat(self.versus.seat)
            return (env_state, timestep, rnn), (view.reward, view.done)

        _, (rewards, dones) = jax.lax.scan(
            play,
            (env_state, timestep, eval_carry),
            jax.random.split(play_key, self.evaluation_steps),
        )
        state, scores, counts = state.record(members, opponents, rewards, dones, self.window)
        evaluated = (
            state.evaluated
            + self.evaluation_steps
            * self.environment.num_envs
            * self.environment.num_agents
        )
        return state.replace(evaluated=evaluated), scores, counts

    def update(
        self, state: NeuPLState, key: Key, transitions: Transition, algorithm_state
    ) -> NeuPLState:
        evaluation_key, sample_key = jax.random.split(key)
        def solve(state):
            state, scores, counts = self.evaluate(state, evaluation_key, algorithm_state)
            return state, self.solver(state.payoffs), scores, counts

        def keep(state):
            return state, state.strategies, jnp.zeros(self.groups), jnp.zeros(self.groups)

        solving = jnp.mod(state.iteration + 1, self.solve_interval) == 0
        state, strategies, scores, counts = jax.lax.cond(solving, solve, keep, state)
        moved = jnp.abs(strategies - state.strategies).sum(axis=1) > self.tolerance
        rematch = jnp.mod(state.iteration + 1, self.match_interval) == 0
        members, opponents = self.sample(sample_key, strategies)
        state = state.replace(
            strategies=strategies,
            num_games=jnp.where(moved[:, None] | moved[None, :], 0.0, state.num_games),
            members=jnp.where(rematch, members, state.members),
            opponents=jnp.where(rematch, opponents, state.opponents),
        )

        num_episodes = counts.sum()
        payoffs = jnp.sum(strategies * state.payoffs, axis=1)
        metrics = {
            "neupl/num_policies": 1.0 + self.distinct(strategies).sum(),
            "neupl/evaluation_episodes": num_episodes,
            "neupl/evaluation_return": jnp.where(
                num_episodes > 0.0, scores.sum() / jnp.maximum(num_episodes, 1.0), jnp.nan
            ),
        }
        for index in range(1, self.size):
            metrics[f"policy_{index}/payoff"] = payoffs[index]
        lox.log(metrics)

        return state.replace(iteration=state.iteration + 1)

    def __call__(self, key, state):
        pit_state: NeuPLState = state.pit_state
        population = state.algorithm_state.algorithm_state.replace(
            strategies=pit_state.strategies,
            members=pit_state.members,
            opponents=pit_state.opponents,
        )
        algorithm_state = state.algorithm_state.replace(
            algorithm_state=population,
        )
        rivals = self.rivals(
            pit_state.sink,
            algorithm_state.params,
            pit_state.strategies,
            pit_state.members,
            pit_state.opponents,
        )
        algorithm_state, carry = self.versus.seat_rivals(
            algorithm_state, state.carry, key, state.timestep, rivals
        )
        return state.replace(
            algorithm_state=algorithm_state,
            carry=carry,
            step=state.step + pit_state.evaluated,
            pit_state=pit_state.replace(evaluated=jnp.zeros_like(pit_state.evaluated)),
        )


def conditioned_rival(algorithm, size: int):
    while isinstance(algorithm, Wrapper):
        algorithm = algorithm.algorithm

    def observe(view, strategy, opponent):
        batch, *_ = view.terminated.shape
        return view.replace(
            obs=condition(
                view.obs,
                jnp.broadcast_to(strategy, (batch, size)),
                jnp.broadcast_to(opponent, (batch, size)),
            )
        )

    def initialize(key: Key, view) -> tuple[PyTree, PyTree]:
        zeros = jnp.zeros((size,), jnp.float32)
        state, carry = algorithm.init(key, observe(view, zeros, zeros))
        return state.params, carry

    def play(carry, params, view, key, temperature):
        _, carry, action, _ = algorithm.step(
            RivalState(params=params["params"], step=jnp.int32(0)),
            carry,
            key,
            observe(view, params["strategy"], params["opponent"]),
            temperature=temperature,
        )
        return carry, action

    return play, initialize


def make(
    algorithm: Algorithm,
    environment: Environment,
    play=None,
    initialize=None,
    size: int = 8,
    groups: int = 16,
    solver: Callable[[Array], Array] | None = None,
    sink=None,
    load=lambda checkpoint: checkpoint,
    match_interval: int = 1,
    solve_interval: int = 10,
    evaluation_steps: int = 64,
    window: float = 50.0,
    tolerance: float = 0.05,
    seat: int = 0,
    temperature: float = 1.0,
) -> tuple[Versus, Environment, NeuPL, Lap]:
    assert environment.num_agents == 2, (
        f"NeuPL seats learners against rivals, so it needs an environment with two agents, "
        f"not {environment.num_agents}"
    )
    population = NeuralPopulation(algorithm, size=size, groups=groups)
    if play is None:
        play, initialize = conditioned_rival(algorithm, size)

    def initialize_rival(key: Key, joint) -> tuple[PyTree, PyTree]:
        params, carry = initialize(key, joint)
        blank = jnp.zeros((size,), jnp.float32)
        return {"params": params, "strategy": blank, "opponent": blank}, carry

    versus = Versus(
        population,
        play,
        initialize_rival,
        groups=groups,
        seat=seat,
        temperature=temperature,
    )
    pit = NeuPL(
        population=population,
        versus=versus,
        environment=environment,
        solver=solver or PSRONash(),
        sink=None if sink is None else load(sink),
        match_interval=match_interval,
        solve_interval=solve_interval,
        evaluation_steps=evaluation_steps,
        window=window,
        tolerance=tolerance,
        temperature=temperature,
    )
    return versus, environment, pit, Lap()
