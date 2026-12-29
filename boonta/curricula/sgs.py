from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.environments.wrappers import UED
from boonta.environments.wrappers.ued import UEDState
from boonta.podracers.podracer import Pit
from boonta.utils import Array, Key, PyTree
from boonta.utils.typing import Environment


@struct.dataclass
class SGSState:
    levels: PyTree
    outcomes: Array
    cursors: Array
    num_episodes: Array
    episode_returns: Array = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class SGS(Pit):
    environment: UED
    num_levels: int
    num_envs: int
    window: int
    target_success_rate: float
    concentration: float
    epsilon: float
    temperature: float
    generate_level: Callable[[Key], PyTree]
    threshold: float = 0.0
    success_key: str | None = None

    def __post_init__(self):
        assert self.epsilon > 0, f"Expected epsilon ({self.epsilon}) to be positive."
        assert self.temperature >= 1, (
            f"Expected temperature ({self.temperature}) to be at least 1."
        )

    def success_rates(self, state: SGSState) -> Array:
        num_samples = jnp.minimum(state.num_episodes, self.window)
        return jnp.where(
            num_samples > 0,
            state.outcomes.sum(axis=-1) / jnp.maximum(num_samples, 1),
            self.target_success_rate,
        )

    def sampling_weights(self, state: SGSState) -> Array:
        rates = self.success_rates(state)
        alpha = self.concentration * self.target_success_rate
        beta = self.concentration * (1.0 - self.target_success_rate)
        scores = (rates + self.epsilon) ** alpha * (1.0 - rates + self.epsilon) ** beta
        logits = jnp.log(jnp.maximum(scores, self.epsilon) + self.epsilon)
        return jax.nn.softmax(logits / self.temperature)

    def score_episodes(
        self, state: SGSState, trajectory: Trajectory
    ) -> tuple[Array, Array, Array]:
        timesteps = jax.tree.map(lambda leaf: leaf[1:], trajectory.timesteps)
        num_steps, num_envs, *_ = timesteps.reward.shape
        dones = timesteps.done.reshape(num_steps, num_envs, -1).all(axis=-1)

        if self.success_key is not None:
            episode_returns = state.episode_returns
            metric = jnp.asarray(timesteps.info[self.success_key], jnp.float32)
        else:
            rewards = (
                timesteps.reward.astype(jnp.float32)
                .reshape(num_steps, num_envs, -1)
                .mean(axis=-1)
            )

            def accumulate(episode_returns, step):
                reward, done = step
                episode_returns = episode_returns + reward
                return jnp.where(done, 0.0, episode_returns), episode_returns

            episode_returns, metric = jax.lax.scan(
                accumulate, state.episode_returns, (rewards, dones)
            )

        successes = (
            (metric > self.threshold)
            .astype(jnp.float32)
            .reshape(num_steps, num_envs, -1)
            .mean(axis=-1)
        )
        levels = timesteps.info["theta"].reshape(num_steps, num_envs)
        level_indices = jnp.where(dones & (levels >= 0), levels, self.num_levels)
        return episode_returns, level_indices.reshape(-1), successes.reshape(-1)

    def update_scores(
        self, state: SGSState, level_indices: Array, successes: Array
    ) -> tuple[SGSState, Array]:
        num_new = (
            jnp.zeros(self.num_levels, jnp.int32).at[level_indices].add(1, mode="drop")
        )
        order = jnp.argsort(level_indices, stable=True)
        level_indices = level_indices[order]
        successes = successes[order]
        group_starts = jnp.cumsum(num_new) - num_new
        clamped = jnp.minimum(level_indices, self.num_levels - 1)
        num_transitions, *_ = level_indices.shape
        offsets = jnp.arange(num_transitions, dtype=jnp.int32) - group_starts[clamped]
        in_window = (level_indices < self.num_levels) & (
            offsets >= num_new[clamped] - self.window
        )
        positions = (state.cursors[clamped] + offsets) % self.window
        outcomes = state.outcomes.at[
            jnp.where(in_window, level_indices, self.num_levels), positions
        ].set(successes, mode="drop")
        return (
            state.replace(
                outcomes=outcomes,
                cursors=(state.cursors + num_new) % self.window,
                num_episodes=state.num_episodes + num_new,
            ),
            num_new,
        )

    def init(self, key: Key, state: PyTree) -> SGSState:
        levels = jax.vmap(self.generate_level)(jax.random.split(key, self.num_levels))
        return SGSState(
            levels=levels,
            outcomes=jnp.zeros((self.num_levels, self.window), jnp.float32),
            cursors=jnp.zeros(self.num_levels, jnp.int32),
            num_episodes=jnp.zeros(self.num_levels, jnp.int32),
            episode_returns=jnp.zeros(self.num_envs, jnp.float32),
        )

    def update(
        self,
        state: SGSState,
        key: Key,
        trajectory: Trajectory,
        algorithm_state: PyTree,
        aux: PyTree = None,
    ) -> SGSState:
        episode_returns, level_indices, successes = self.score_episodes(
            state, trajectory
        )
        state, num_new = self.update_scores(
            state.replace(episode_returns=episode_returns), level_indices, successes
        )
        self.report(state, num_new)
        return state

    def report(self, state: SGSState, num_new: Array) -> None:
        visited = state.num_episodes > 0
        rates = self.success_rates(state)
        weights = self.sampling_weights(state)
        num_visited = visited.sum()
        lox.log(
            {
                "sgs/success_rate": jnp.where(
                    num_visited > 0,
                    jnp.where(visited, rates, 0.0).sum() / jnp.maximum(num_visited, 1),
                    jnp.nan,
                ),
                "sgs/weighted_success_rate": (weights * rates).sum(),
                "sgs/visited_fraction": visited.mean(),
                "sgs/num_episodes": num_new.sum(),
                "sgs/effective_levels": 1.0 / jnp.sum(weights**2),
            }
        )

    def __call__(self, key: Key, state):
        sgs_state = state.pit_state
        weights = self.sampling_weights(sgs_state)

        def set_levels(node):
            if isinstance(node, UEDState):
                return self.environment.update(
                    node, key, theta=sgs_state.levels, weights=weights
                )
            return node

        environment_state = jax.tree.map(
            set_levels,
            state.environment_state,
            is_leaf=lambda node: isinstance(node, UEDState),
        )
        return state.replace(environment_state=environment_state)


def make(
    algorithm: Algorithm,
    environment: Environment,
    num_levels: int,
    generate_level: Callable[[Key], PyTree],
    window: int = 100,
    target_success_rate: float = 0.5,
    concentration: float = 1.0,
    epsilon: float = 1e-4,
    temperature: float = 2.0,
    threshold: float = 0.0,
    success_key: str | None = None,
    **kwargs,
) -> tuple[Algorithm, UED, SGS]:
    pit = SGS(
        UED(environment),
        num_levels=num_levels,
        num_envs=environment.num_envs,
        window=window,
        target_success_rate=target_success_rate,
        concentration=concentration,
        epsilon=epsilon,
        temperature=temperature,
        generate_level=generate_level,
        threshold=threshold,
        success_key=success_key,
    )
    return algorithm, pit.environment, pit
