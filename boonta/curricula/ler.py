from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import lox

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers import Wrapper
from boonta.buffer import Buffer
from boonta.podracers.podracer import Pit
from boonta.utils import Array, Key, PyTree, remove_feature_axis
from boonta.utils.typing import Environment


def continuous_learnability(
    policy: Callable[[PyTree, PyTree], Any],
    critic: Callable[[PyTree, PyTree, Array], Array],
    num_actions: int = 2,
) -> Callable[[PyTree, Trajectory, Key], Array]:
    assert num_actions >= 2, (
        f"Expected num_actions to be at least 2, got {num_actions}."
    )

    def score(state: PyTree, trajectory: Trajectory, key: Key) -> Array:
        num_steps, batch_size, *_ = trajectory.rewards.shape
        observations = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
            trajectory.observations,
        )
        dist = policy(state, observations)
        actions = dist.sample(seed=key, sample_shape=(num_actions,))
        repeated_observations = jax.tree.map(
            lambda leaf: jnp.broadcast_to(
                leaf[None], (num_actions, *leaf.shape)
            ).reshape(-1, *leaf.shape[1:]),
            observations,
        )
        q_values = remove_feature_axis(
            critic(
                state,
                repeated_observations,
                actions.reshape(-1, *actions.shape[2:]),
            )
        ).reshape(-1, num_actions, num_steps * batch_size)
        num_critics, *_ = q_values.shape
        centered = q_values - q_values.mean(axis=1, keepdims=True)
        if num_critics >= 2:
            variance = jnp.sum(centered[0] * centered[1], axis=0) / (num_actions - 1)
        else:
            variance = jnp.sum(centered[0] ** 2, axis=0) / (num_actions - 1)
        scores = jnp.sqrt(jnp.maximum(variance, 0.0))
        return scores.reshape(num_steps, batch_size).mean(axis=0)

    return score


def discrete_learnability(
    policy: Callable[[PyTree, PyTree], Any],
) -> Callable[[PyTree, Trajectory, Key], Array]:
    def score(state: PyTree, trajectory: Trajectory, key: Key) -> Array:
        del key
        num_steps, batch_size, *_ = trajectory.rewards.shape
        observations = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
            trajectory.observations,
        )
        dist = policy(state, observations)
        q_values = dist.preferences
        probs = dist.probs
        mean = jnp.sum(probs * q_values, axis=-1, keepdims=True)
        variance = jnp.sum(probs * (q_values - mean) ** 2, axis=-1)
        scores = jnp.sqrt(jnp.maximum(variance, 0.0))
        return scores.reshape(num_steps, batch_size).mean(axis=0)

    return score


@dataclass
class LER(Wrapper):
    learnability: Callable[[PyTree, Trajectory, Key], Array]
    num_batches: int | None = 1
    epsilon: float = 1e-6
    top_k_fraction: float | None = 0.5
    floor: float = 0.15

    def __post_init__(self):
        assert (
            isinstance(self.algorithm.buffer, Buffer) and self.algorithm.buffer.weighted
        ), "LER requires an algorithm with a weighted buffer (set weight_exponent)."
        if self.num_batches is not None:
            assert self.num_batches >= 1, (
                f"Expected num_batches to be at least 1, got {self.num_batches}."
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

    def unwrap(self, state):
        return {"": (self.algorithm, state)}

    def priorities(self, scores: Array) -> Array:
        if self.top_k_fraction is not None:
            threshold = jnp.quantile(scores, 1.0 - self.top_k_fraction)
            return jnp.where(scores >= threshold, 1.0, self.floor)
        return jnp.maximum(scores, 0.0) + self.epsilon

    def update(self, state, key: Key, trajectory: Trajectory):
        update_key, score_key = jax.random.split(key)
        state, aux = self.algorithm.update(state, update_key, trajectory)

        def update_weights(buffer_state):
            batch = aux["batch"]
            indices, trajectories = batch.indices, batch.trajectory
            if self.num_batches is not None:
                indices, trajectories = jax.tree.map(
                    lambda leaf: leaf[-self.num_batches :],
                    (indices, trajectories),
                )
            num_batches, *_ = indices.shape
            keys = jax.random.split(score_key, num_batches)

            def refresh(buffer_state, step):
                batch_indices, batch_trajectory, batch_key = step
                scores = self.learnability(state, batch_trajectory, batch_key)
                priorities = self.priorities(scores)
                lox.log({"ler/score": scores.mean(), "ler/priority": priorities.mean()})
                return (
                    self.algorithm.buffer.set_weights(
                        buffer_state, batch_indices, priorities
                    ),
                    None,
                )

            buffer_state, _ = jax.lax.scan(
                refresh, buffer_state, (indices, trajectories, keys)
            )
            return buffer_state

        buffer_state = jax.lax.cond(
            self.algorithm.buffer.can_sample(state.buffer_state),
            update_weights,
            lambda buffer_state: buffer_state,
            state.buffer_state,
        )
        return state.replace(buffer_state=buffer_state), aux


def make(
    algorithm: Algorithm, environment: Environment, **hyperparameters
) -> tuple[LER, Environment, Pit]:
    return LER(algorithm, **hyperparameters), environment, Pit()
