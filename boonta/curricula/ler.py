from dataclasses import dataclass
from functools import singledispatch

import jax
import jax.numpy as jnp
import lox
from flashbax.buffers.prioritised_trajectory_buffer import PrioritisedTrajectoryBuffer

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.algorithms.dqn import DQN, DQNState
from boonta.algorithms.sac import SAC, SACState
from boonta.podracers.podracer import Pit
from boonta.utils import (
    Array,
    Key,
    PyTree,
    conditional_update,
    remove_feature_axis,
)
from boonta.utils.typing import Environment


def _observations(trajectory: Trajectory):
    num_steps, batch_size, *_ = trajectory.rewards.shape
    num_items = num_steps * batch_size
    observations = jax.tree.map(
        lambda leaf: leaf.reshape(num_items, *leaf.shape[2:]),
        trajectory.observations,
    )
    return num_steps, batch_size, num_items, observations


@singledispatch
def learnability(
    algorithm: Algorithm,
    state: PyTree,
    trajectory: Trajectory,
    key: Key,
    num_actions: int = 2,
) -> Array:
    raise TypeError(f"LER does not support {type(algorithm).__name__}.")


@learnability.register
def _(
    algorithm: SAC,
    state: SACState,
    trajectory: Trajectory,
    key: Key,
    num_actions: int = 2,
) -> Array:
    assert num_actions >= 2, (
        f"Expected num_actions to be at least 2, got {num_actions}."
    )
    num_steps, batch_size, num_items, observations = _observations(trajectory)

    dist = algorithm.actor.apply(state.params, observations, temperature=1.0)
    actions = dist.sample(seed=key, sample_shape=(num_actions,))
    repeated_observations = jax.tree.map(
        lambda leaf: jnp.broadcast_to(
            leaf[None], (num_actions, *leaf.shape)
        ).reshape(num_actions * num_items, *leaf.shape[1:]),
        observations,
    )
    q_values = remove_feature_axis(
        algorithm.critic.apply(
            state.target_critic_params,
            repeated_observations,
            actions.reshape(num_actions * num_items, *actions.shape[2:]),
        )
    ).reshape(-1, num_actions, num_items)
    centered = q_values - q_values.mean(axis=1, keepdims=True)
    if q_values.shape[0] >= 2:
        variance = jnp.sum(centered[0] * centered[1], axis=0) / (num_actions - 1)
    else:
        variance = jnp.sum(centered[0] ** 2, axis=0) / (num_actions - 1)
    scores = jnp.sqrt(jnp.maximum(variance, 0.0))
    return scores.reshape(num_steps, batch_size).mean(axis=0)


@learnability.register
def _(
    algorithm: DQN,
    state: DQNState,
    trajectory: Trajectory,
    key: Key,
    num_actions: int = 2,
) -> Array:
    del key, num_actions
    num_steps, batch_size, _, observations = _observations(trajectory)

    temperature = algorithm.exploration_schedule(state.step)
    dist = algorithm.network.apply(
        state.target_params, observations, temperature=temperature
    )
    q_values = dist.preferences
    probs = dist.probs
    mean = jnp.sum(probs * q_values, axis=-1, keepdims=True)
    variance = jnp.sum(probs * (q_values - mean) ** 2, axis=-1)
    scores = jnp.sqrt(jnp.maximum(variance, 0.0))
    return scores.reshape(num_steps, batch_size).mean(axis=0)


@dataclass
class LER(Pit):
    algorithm: SAC | DQN
    num_batches: int = 1
    num_actions: int = 2
    epsilon: float = 1e-6
    top_k_fraction: float | None = 0.5
    floor: float = 0.15

    def __post_init__(self):
        assert (
            learnability.dispatch(type(self.algorithm))
            is not learnability.dispatch(object)
        ), (
            f"LER does not support {type(self.algorithm).__name__}."
        )
        assert isinstance(self.algorithm.buffer, PrioritisedTrajectoryBuffer), (
            "LER requires an algorithm with a prioritised buffer."
        )
        assert self.num_batches >= 1, (
            f"Expected num_batches to be at least 1, got {self.num_batches}."
        )
        assert self.num_actions >= 2, (
            f"Expected num_actions to be at least 2, got {self.num_actions}."
        )
        assert self.epsilon >= 0.0, (
            f"Expected epsilon to be at least 0, got {self.epsilon}."
        )
        if self.top_k_fraction is not None:
            assert 0.0 < self.top_k_fraction < 1.0, (
                f"Expected top_k_fraction in (0, 1), got {self.top_k_fraction}."
            )
            assert 0.0 <= self.floor <= 1.0, (
                f"Expected floor in [0, 1], got {self.floor}."
            )

    def priorities(self, scores: Array) -> Array:
        if self.top_k_fraction is not None:
            threshold = jnp.quantile(scores, 1.0 - self.top_k_fraction)
            return jnp.where(scores >= threshold, 1.0, self.floor)
        return jnp.maximum(scores, 0.0) + self.epsilon

    def __call__(self, key: Key, state):
        algorithm_state = state.algorithm_state
        buffer = self.algorithm.buffer
        buffer_state = algorithm_state.buffer_state

        def refresh(buffer_state, key):
            sample_key, score_key = jax.random.split(key)
            batch = buffer.sample(buffer_state, sample_key)
            timesteps, actions, aux = jax.tree.map(
                lambda leaf: jnp.swapaxes(leaf, 0, 1),
                batch.experience,
            )
            trajectory = Trajectory(
                timesteps=timesteps,
                actions=jax.tree.map(lambda leaf: leaf[:-1], actions),
                aux=jax.tree.map(lambda leaf: leaf[:-1], aux),
            )
            scores = learnability(
                self.algorithm,
                algorithm_state,
                trajectory,
                score_key,
                num_actions=self.num_actions,
            )
            priorities = self.priorities(scores)
            lox.log({"ler/score": scores.mean(), "ler/priority": priorities.mean()})
            return buffer.set_priorities(buffer_state, batch.indices, priorities), None

        keys = jax.random.split(key, self.num_batches)
        updated, _ = jax.lax.scan(refresh, buffer_state, keys)
        buffer_state = conditional_update(
            updated, buffer_state, buffer.can_sample(buffer_state)
        )
        return state.replace(
            algorithm_state=algorithm_state.replace(buffer_state=buffer_state)
        )


def make(
    algorithm: Algorithm, environment: Environment, **hyperparameters
) -> tuple[Algorithm, Environment, LER]:
    return algorithm, environment, LER(algorithm, **hyperparameters)
