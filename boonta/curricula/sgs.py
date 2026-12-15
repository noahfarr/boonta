from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.algorithms import Algorithm
from boonta.environments.wrappers import UED
from boonta.environments.wrappers.ued import UEDState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree
from boonta.utils.typing import Environment


def return_above(
    episode_returns: Array, timesteps: Timestep, threshold: float = 0.0
) -> Array:
    return episode_returns > threshold


def info_flag(
    episode_returns: Array, timesteps: Timestep, key: str = "success"
) -> Array:
    return jnp.asarray(timesteps.info[key], jnp.float32) > 0.0


@struct.dataclass
class SuccessBuffer:
    levels: PyTree
    history: Array
    cursor: Array
    counts: Array
    weights: Array
    episode_returns: Array = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class SGS(Pit):
    environment: UED
    num_levels: int
    num_envs: int
    window: int
    target: float
    concentration: float
    epsilon: float
    generate_level: Callable[[Key], PyTree]
    success: Callable[[Array, Timestep], Array] = return_above

    def success_rates(self, buffer: SuccessBuffer) -> Array:
        filled = jnp.minimum(buffer.counts, self.window)
        return jnp.where(
            filled > 0,
            buffer.history.sum(axis=-1) / jnp.maximum(filled, 1),
            self.target,
        )

    def sampling_weights(self, rates: Array) -> Array:
        raw = (rates + self.epsilon) ** (self.concentration * self.target) * (
            1.0 - rates + self.epsilon
        ) ** (self.concentration * (1.0 - self.target))
        total = raw.sum()
        return jnp.where(
            total > 0,
            raw / jnp.where(total > 0, total, 1.0),
            1.0 / self.num_levels,
        )

    def record(
        self, buffer: SuccessBuffer, trajectory: Trajectory
    ) -> tuple[SuccessBuffer, Array]:
        steps = jax.tree.map(lambda leaf: leaf[1:], trajectory.timesteps)
        num_steps, num_envs, *_ = steps.reward.shape
        rewards = (
            steps.reward.astype(jnp.float32)
            .reshape(num_steps, num_envs, -1)
            .mean(axis=-1)
        )
        dones = steps.done.reshape(num_steps, num_envs, -1).all(axis=-1)

        def accumulate(running, step):
            reward, done = step
            running = running + reward
            return jnp.where(done, 0.0, running), running

        episode_returns, completed = jax.lax.scan(
            accumulate, buffer.episode_returns, (rewards, dones)
        )
        outcomes = (
            jnp.asarray(self.success(completed, steps), jnp.float32)
            .reshape(num_steps, num_envs, -1)
            .mean(axis=-1)
        )
        theta = steps.info["theta"].reshape(num_steps, num_envs)
        slots = jnp.where(dones & (theta >= 0), theta, self.num_levels).reshape(-1)
        flat_outcomes = outcomes.reshape(-1)

        added = jnp.zeros(self.num_levels, jnp.int32).at[slots].add(1, mode="drop")
        order = jnp.argsort(slots, stable=True)
        sorted_slots = slots[order]
        sorted_outcomes = flat_outcomes[order]
        starts = jnp.cumsum(added) - added
        safe_slots = jnp.minimum(sorted_slots, self.num_levels - 1)
        num_events, *_ = sorted_slots.shape
        offsets = jnp.arange(num_events, dtype=jnp.int32) - starts[safe_slots]
        keep = (sorted_slots < self.num_levels) & (
            offsets >= added[safe_slots] - self.window
        )
        columns = (buffer.cursor[safe_slots] + offsets) % self.window
        history = buffer.history.at[
            jnp.where(keep, sorted_slots, self.num_levels), columns
        ].set(sorted_outcomes, mode="drop")

        buffer = buffer.replace(
            history=history,
            cursor=(buffer.cursor + added) % self.window,
            counts=buffer.counts + added,
            episode_returns=episode_returns,
        )
        weights = self.sampling_weights(self.success_rates(buffer))
        return buffer.replace(weights=weights), added

    def init(self, key: Key, state: PyTree) -> SuccessBuffer:
        levels = jax.vmap(self.generate_level)(jax.random.split(key, self.num_levels))
        return SuccessBuffer(
            levels=levels,
            history=jnp.zeros((self.num_levels, self.window), jnp.float32),
            cursor=jnp.zeros(self.num_levels, jnp.int32),
            counts=jnp.zeros(self.num_levels, jnp.int32),
            weights=jnp.full(self.num_levels, 1.0 / self.num_levels, jnp.float32),
            episode_returns=jnp.zeros(self.num_envs, jnp.float32),
        )

    def update(
        self,
        buffer: SuccessBuffer,
        key: Key,
        trajectory: Trajectory,
        algorithm_state: PyTree,
    ) -> SuccessBuffer:
        buffer, added = self.record(buffer, trajectory)
        self.report(buffer, added)
        return buffer

    def report(self, buffer: SuccessBuffer, added: Array) -> None:
        visited = buffer.counts > 0
        rates = self.success_rates(buffer)
        num_visited = visited.sum()
        lox.log(
            {
                "sgs/success_rate": jnp.where(
                    num_visited > 0,
                    jnp.where(visited, rates, 0.0).sum() / jnp.maximum(num_visited, 1),
                    jnp.nan,
                ),
                "sgs/weighted_success_rate": (buffer.weights * rates).sum(),
                "sgs/visited_fraction": visited.mean(),
                "sgs/episodes": added.sum(),
                "sgs/effective_slots": 1.0 / jnp.sum(buffer.weights**2),
            }
        )

    def __call__(self, key: Key, state):
        buffer = state.pit_state

        def assign(node):
            if isinstance(node, UEDState):
                return self.environment.update(
                    node,
                    key,
                    theta=buffer.levels,
                    weights=buffer.weights,
                    restart=jnp.any(node.playing < 0),
                )
            return node

        environment_state = jax.tree.map(
            assign,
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
    target: float = 0.5,
    concentration: float = 2.0,
    epsilon: float = 1e-4,
    success: Callable[[Array, Timestep], Array] = return_above,
    **kwargs,
) -> tuple[Algorithm, UED, SGS, Lap]:
    pit = SGS(
        UED(environment),
        num_levels=num_levels,
        num_envs=environment.num_envs,
        window=window,
        target=target,
        concentration=concentration,
        epsilon=epsilon,
        generate_level=generate_level,
        success=success,
    )
    return algorithm, pit.environment, pit, Lap()
