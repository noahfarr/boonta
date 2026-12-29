from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers.population import Population
from boonta.algorithms.wrappers.versus import Opponent, Versus, VersusState
from boonta.buffers import BufferState
from boonta.podracers.podracer import Pit
from boonta.utils import Array, Key, PyTree
from boonta.utils.typing import Environment


def pfsp(winrates: Array, valid: Array) -> Array:
    weights = jnp.where(valid, (1.0 - jnp.clip(winrates, 0.0, 1.0)) ** 2, 0.0)
    weights = jnp.where(weights.sum() > 1e-8, weights, valid.astype(jnp.float32))
    return weights / jnp.maximum(weights.sum(), 1e-8)


@dataclass
class Role:
    max_rounds: int | None = None
    min_winrate: float | None = None
    min_games: float = 10.0

    def match(self, winrates: Array, valid: Array, index: int) -> Array:
        return pfsp(winrates, valid)

    def admit(
        self, probs: Array, winrates: Array, num_games: Array, num_rounds: Array
    ) -> Array:
        periodic = (
            num_rounds >= self.max_rounds
            if self.max_rounds is not None
            else jnp.array(False)
        )
        if self.min_winrate is None:
            return periodic
        probs = jnp.where(num_games >= self.min_games, probs, 0.0)
        mean_winrate = jnp.sum(probs * winrates) / jnp.maximum(probs.sum(), 1e-8)
        return periodic | ((probs.sum() >= 0.5) & (mean_winrate >= self.min_winrate))

    def reset(self, live: PyTree, initial: PyTree) -> PyTree | None:
        return None


@dataclass
class MainPlayer(Role):
    self_play_probability: float = 0.35
    max_rounds: int | None = 5

    def match(self, winrates: Array, valid: Array, index: int) -> Array:
        probs = (1.0 - self.self_play_probability) * pfsp(winrates, valid)
        return probs.at[index].add(self.self_play_probability)


@dataclass
class MainExploiter(Role):
    targets: tuple[int, ...] = (0,)
    min_winrate: float | None = 0.65
    max_rounds: int | None = 10

    def match(self, winrates: Array, valid: Array, index: int) -> Array:
        capacity, *_ = valid.shape
        mask = valid & jnp.isin(
            jnp.arange(capacity), jnp.array(tuple(self.targets), jnp.int32)
        )
        return pfsp(winrates, jnp.where(mask.any(), mask, valid))

    def reset(self, live: PyTree, initial: PyTree) -> PyTree:
        target, *_ = self.targets
        return jax.tree.map(lambda leaf: leaf[target], live)


@dataclass
class LeagueExploiter(Role):
    min_winrate: float | None = 0.70
    max_rounds: int | None = 10

    def reset(self, live: PyTree, initial: PyTree) -> PyTree:
        return initial


@struct.dataclass(frozen=True)
class LeagueState:
    params: PyTree
    initial_states: PyTree
    num_policies: Array
    winrates: Array
    num_games: Array
    opponents: Array
    resets: Array
    num_rounds: Array
    iteration: Array
    episode_returns: Array = struct.field(metadata={"partition_spec": P("data")})

    def sync(self, live: PyTree) -> "LeagueState":
        num_learners, _ = self.winrates.shape
        params = jax.tree.map(
            lambda table, value: table.at[:num_learners].set(value), self.params, live
        )
        return self.replace(params=params)

    def record(
        self, rewards: Array, dones: Array, window: float
    ) -> tuple["LeagueState", Array, Array]:
        num_learners, capacity = self.winrates.shape
        lane_width, lanes, _ = self.episode_returns.shape
        num_steps, *_ = rewards.shape
        shape = (num_steps, lane_width, lanes, num_learners)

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
        lane_outcomes = jnp.nansum(
            0.5 * (jnp.clip(completed, -1.0, 1.0) + 1.0), axis=(0, 1)
        )
        lane_num_episodes = jnp.isfinite(completed).sum(axis=(0, 1)).astype(jnp.float32)

        def update_learner(winrate, num_games, slots, scores, counts):
            score_sum = jnp.zeros(capacity, jnp.float32).at[slots].add(scores)
            num_episodes = jnp.zeros(capacity, jnp.float32).at[slots].add(counts)
            next_num_games = jnp.minimum(num_games + num_episodes, window)
            step_size = jnp.minimum(
                num_episodes / jnp.maximum(next_num_games, 1e-8), 1.0
            )
            batch_winrate = score_sum / jnp.maximum(num_episodes, 1.0)
            return winrate + step_size * (batch_winrate - winrate), next_num_games

        winrates, num_games = jax.vmap(update_learner, in_axes=(0, 0, 1, 1, 1))(
            self.winrates,
            self.num_games,
            self.opponents,
            lane_outcomes,
            lane_num_episodes,
        )
        state = self.replace(
            winrates=winrates, num_games=num_games, episode_returns=episode_returns
        )
        return state, lane_outcomes, lane_num_episodes

    def archive(
        self, member: PyTree, num_initial_policies: int, weights: Array, when: Array
    ) -> "LeagueState":
        _, capacity = self.winrates.shape
        is_archive = jnp.arange(capacity) >= num_initial_policies
        easiest = jnp.argmax(
            jnp.where(is_archive, weights @ self.winrates, -1.0)
        ).astype(jnp.int32)
        slot = jnp.where(self.num_policies < capacity, self.num_policies, easiest)
        params = jax.tree.map(
            lambda table, value: table.at[slot].set(
                jnp.where(when, value, table[slot])
            ),
            self.params,
            member,
        )
        return self.replace(
            params=params,
            num_policies=jnp.minimum(
                self.num_policies + when.astype(jnp.int32), capacity
            ),
            winrates=self.winrates.at[:, slot].set(
                jnp.where(when, 0.5, self.winrates[:, slot])
            ),
            num_games=self.num_games.at[:, slot].set(
                jnp.where(when, 0.0, self.num_games[:, slot])
            ),
        )

    def reset_learners(self, mask: Array) -> "LeagueState":
        return self.replace(
            winrates=jnp.where(mask[:, None], 0.5, self.winrates),
            num_games=jnp.where(mask[:, None], 0.0, self.num_games),
            episode_returns=jnp.where(
                mask[None, None, :], jnp.nan, self.episode_returns
            ),
        )

    def assign(self, opponents: Array) -> "LeagueState":
        return self.replace(
            opponents=opponents,
            episode_returns=jnp.where(
                (opponents != self.opponents)[None, :, :], jnp.nan, self.episode_returns
            ),
        )


@dataclass
class League(Pit):
    algorithm: Versus
    learners: list[Role]
    references: tuple[PyTree, ...] = ()
    capacity: int = 64
    lanes: int = 1
    match_interval: int = 1
    window: float = 50.0

    @property
    def population(self) -> Population:
        return self.algorithm.algorithm

    @property
    def num_initial_policies(self) -> int:
        return len(self.learners) + len(self.references)

    def __post_init__(self):
        if self.num_initial_policies > self.capacity:
            raise ValueError(
                f"Expected capacity ({self.capacity}) to hold {len(self.learners)} "
                f"learners and {len(self.references)} references."
            )
        if self.lanes < 1 or self.match_interval < 1:
            raise ValueError("Expected lanes and match_interval to be at least 1.")
        for role in self.learners:
            if isinstance(role, MainExploiter):
                target, *_ = role.targets
                if not (0 <= target < len(self.learners)):
                    raise ValueError(
                        f"MainExploiter target ({target}) must be a learner index in [0, {len(self.learners)})."
                    )

    def sample_opponents(self, key: Key, winrates: Array, num_policies: Array) -> Array:
        valid = jnp.arange(self.capacity) < num_policies
        return jnp.stack(
            [
                jax.random.categorical(
                    jax.random.fold_in(key, index),
                    jnp.log(role.match(winrates[index], valid, index)),
                    shape=(self.lanes,),
                )
                for index, role in enumerate(self.learners)
            ],
            axis=1,
        )

    def init(self, key: Key, state) -> LeagueState:
        num_envs, *_ = state.timestep.terminated.shape
        num_learners = len(self.learners)
        num_groups = num_learners * self.lanes
        if num_envs % num_groups != 0:
            raise ValueError(
                f"Expected num_envs ({num_envs}) to be divisible by learners × lanes ({num_groups})."
            )
        params = jax.tree.map(
            lambda leaf: (
                jnp.zeros((self.capacity, *leaf.shape[1:]), leaf.dtype)
                .at[:num_learners]
                .set(leaf)
            ),
            state.algorithm_state.params,
        )
        for offset, reference in enumerate(self.references):
            params = jax.tree.map(
                lambda table, value, offset=offset: table.at[num_learners + offset].set(
                    jnp.asarray(value, table.dtype)
                ),
                params,
                reference,
            )
        initial_states = jax.tree.map(
            lambda node: None if isinstance(node, BufferState) else node,
            state.algorithm_state.algorithm_states,
            is_leaf=lambda node: isinstance(node, BufferState),
        )
        num_policies = jnp.int32(self.num_initial_policies)
        winrates = jnp.full((num_learners, self.capacity), 0.5, jnp.float32)
        lane_width = num_envs // num_groups
        return LeagueState(
            params=params,
            initial_states=initial_states,
            num_policies=num_policies,
            winrates=winrates,
            num_games=jnp.zeros((num_learners, self.capacity), jnp.float32),
            opponents=self.sample_opponents(key, winrates, num_policies),
            resets=jnp.zeros((num_learners,), bool),
            num_rounds=jnp.zeros((num_learners,), jnp.int32),
            iteration=jnp.int32(0),
            episode_returns=jnp.zeros(
                (lane_width, self.lanes, num_learners), jnp.float32
            ),
        )

    def update(
        self,
        state: LeagueState,
        key: Key,
        trajectory: Trajectory,
        algorithm_state: VersusState,
        aux: PyTree = None,
    ) -> LeagueState:
        num_learners = len(self.learners)
        live = algorithm_state.params
        state = state.sync(live)
        seat = self.algorithm.seat
        state, lane_outcomes, lane_num_episodes = state.record(
            trajectory.rewards[:, :, seat],
            trajectory.next_dones[:, :, seat],
            self.window,
        )

        rematch = jnp.mod(state.iteration + 1, self.match_interval) == 0
        num_rounds = state.num_rounds + rematch.astype(jnp.int32)
        is_main = jnp.array([type(role).reset is Role.reset for role in self.learners])
        eviction_weights = jnp.where(
            is_main.any(), is_main.astype(jnp.float32), jnp.ones(num_learners)
        )
        eviction_weights = eviction_weights / jnp.maximum(eviction_weights.sum(), 1.0)

        admitted, resets = [], []
        for index, role in enumerate(self.learners):
            probs = role.match(
                state.winrates[index],
                jnp.arange(self.capacity) < state.num_policies,
                index,
            )
            admit = rematch & role.admit(
                probs, state.winrates[index], state.num_games[index], num_rounds[index]
            )
            if self.num_initial_policies < self.capacity:
                params = jax.tree.map(lambda leaf, index=index: leaf[index], live)
                state = state.archive(
                    params, self.num_initial_policies, eviction_weights, admit
                )
            admitted.append(admit)
            resets.append(admit & (type(role).reset is not Role.reset))

        admitted = jnp.stack(admitted)
        resets = jnp.stack(resets)
        state = state.reset_learners(resets)
        opponents = jnp.where(
            rematch,
            self.sample_opponents(key, state.winrates, state.num_policies),
            state.opponents,
        )
        state = state.assign(opponents)

        references = slice(num_learners, self.num_initial_policies)
        metrics = {"league/num_policies": state.num_policies.astype(jnp.float32)}
        for index in range(num_learners):
            num_episodes = lane_num_episodes[:, index].sum()
            outcomes = lane_outcomes[:, index].sum()
            metrics[f"learner_{index}/winrate"] = jnp.where(
                num_episodes > 0.0, outcomes / jnp.maximum(num_episodes, 1.0), jnp.nan
            )
            metrics[f"learner_{index}/num_episodes"] = num_episodes
            metrics[f"learner_{index}/num_admitted"] = admitted[index].astype(
                jnp.float32
            )
            if self.references:
                played = state.num_games[index, references] > 0.0
                metrics[f"learner_{index}/reference_winrate"] = jnp.where(
                    played.any(),
                    jnp.sum(jnp.where(played, state.winrates[index, references], 0.0))
                    / jnp.maximum(played.sum(), 1.0),
                    jnp.nan,
                )
        lox.log(metrics)

        return state.replace(
            resets=resets,
            num_rounds=jnp.where(admitted, jnp.int32(0), num_rounds),
            iteration=state.iteration + 1,
        )

    def __call__(self, key, state):
        pit_state: LeagueState = state.pit_state
        live = jax.tree.map(
            lambda node: None if isinstance(node, BufferState) else node,
            state.algorithm_state.algorithm_states,
            is_leaf=lambda node: isinstance(node, BufferState),
        )
        targets = [
            restarted
            if (
                restarted := role.reset(
                    live,
                    jax.tree.map(
                        lambda leaf, index=index: leaf[index], pit_state.initial_states
                    ),
                )
            )
            is not None
            else jax.tree.map(lambda leaf, index=index: leaf[index], live)
            for index, role in enumerate(self.learners)
        ]
        target = jax.tree.map(lambda *leaves: jnp.stack(leaves), *targets)
        population_state = self.population.reset(
            state.algorithm_state.algorithm_state, target, pit_state.resets
        )
        algorithm_state = state.algorithm_state.replace(
            algorithm_state=population_state
        )
        pit_state = pit_state.sync(algorithm_state.params).replace(
            resets=jnp.zeros_like(pit_state.resets)
        )
        opponents = jax.tree.map(
            lambda leaf: leaf[pit_state.opponents.reshape(-1)], pit_state.params
        )
        algorithm_state, carry = self.algorithm.set_opponents(
            algorithm_state, state.carry, key, state.timestep, opponents
        )
        return state.replace(
            algorithm_state=algorithm_state,
            carry=carry,
            pit_state=pit_state,
        )


def make(
    algorithm: Algorithm,
    environment: Environment,
    learners,
    opponent=None,
    capacity: int = 64,
    lanes: int = 1,
    match_interval: int = 1,
    window: float = 50.0,
    load=lambda checkpoint: checkpoint,
    references=(),
    seat: int = 0,
    temperature: float = 1.0,
) -> tuple[Versus, Environment, League]:
    assert environment.num_agents == 2, (
        f"League seats learners against opponents, so it needs an environment with two agents, "
        f"not {environment.num_agents}."
    )
    learners = [
        learner if isinstance(learner, Role) else Role(**learner)
        for learner in learners
    ]
    if opponent is None:
        opponent = Opponent(getattr(algorithm, "unwrapped", algorithm))
    population = Population(algorithm, count=len(learners))
    algorithm = Versus(
        population,
        opponent,
        groups=len(learners) * lanes,
        seat=seat,
        temperature=temperature,
    )
    pit = League(
        algorithm=algorithm,
        learners=learners,
        references=tuple(load(spec) for spec in references),
        capacity=capacity,
        lanes=lanes,
        match_interval=match_interval,
        window=window,
    )
    return algorithm, environment, pit
