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
    add_feature_axis,
    conditional_update,
    remove_feature_axis,
)
from boonta.utils.typing import Environment


@singledispatch
def td_error(
    algorithm: Algorithm,
    state: PyTree,
    trajectory: Trajectory,
    key: Key,
) -> Array:
    raise TypeError(f"PER does not support {type(algorithm).__name__}.")


@td_error.register
def _(
    algorithm: SAC,
    state: SACState,
    trajectory: Trajectory,
    key: Key,
) -> Array:
    num_steps, batch_size, *_ = trajectory.rewards.shape
    (
        observations,
        next_observations,
        actions,
        rewards,
        terminations,
        truncations,
    ) = jax.tree.map(
        lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
        (
            trajectory.observations,
            trajectory.next_observations,
            trajectory.actions,
            trajectory.rewards,
            trajectory.terminations,
            trajectory.truncations,
        ),
    )

    alpha = jnp.exp(algorithm.alpha.apply(state.alpha_params))
    next_dist = algorithm.actor.apply(state.params, next_observations, temperature=1.0)
    next_action, next_log_prob = next_dist.sample_and_log_prob(seed=key)
    next_q_value = remove_feature_axis(
        algorithm.critic.apply(
            state.target_critic_params, next_observations, next_action
        )
    )
    target_q_value = rewards + algorithm.gamma * (1.0 - terminations) * (
        jnp.min(next_q_value, axis=0) - alpha * next_log_prob
    )
    q_value = remove_feature_axis(
        algorithm.critic.apply(state.critic_params, observations, actions)
    )
    errors = jnp.abs(q_value - target_q_value).mean(axis=0) * (1.0 - truncations)
    return errors.reshape(num_steps, batch_size).mean(axis=0)


@td_error.register
def _(
    algorithm: DQN,
    state: DQNState,
    trajectory: Trajectory,
    key: Key,
) -> Array:
    del key
    num_steps, batch_size, *_ = trajectory.rewards.shape
    (
        observations,
        next_observations,
        actions,
        rewards,
        terminations,
        truncations,
    ) = jax.tree.map(
        lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
        (
            trajectory.observations,
            trajectory.next_observations,
            trajectory.actions,
            trajectory.rewards,
            trajectory.terminations,
            trajectory.truncations,
        ),
    )

    next_q_values = algorithm.network.apply(
        state.target_params, next_observations, temperature=1.0
    ).preferences
    target_q_value = rewards + algorithm.gamma * (1.0 - terminations) * jnp.max(
        next_q_values, axis=-1
    )
    q_values = algorithm.network.apply(
        state.params, observations, temperature=1.0
    ).preferences
    q_value = remove_feature_axis(
        jnp.take_along_axis(q_values, add_feature_axis(actions), axis=-1)
    )
    errors = jnp.abs(q_value - target_q_value) * (1.0 - truncations)
    return errors.reshape(num_steps, batch_size).mean(axis=0)


@dataclass
class PER(Pit):
    algorithm: SAC | DQN
    num_batches: int = 1
    epsilon: float = 1e-6

    def __post_init__(self):
        assert td_error.dispatch(type(self.algorithm)) is not td_error.dispatch(
            object
        ), f"PER does not support {type(self.algorithm).__name__}."
        assert isinstance(self.algorithm.buffer, PrioritisedTrajectoryBuffer), (
            "PER requires an algorithm with a prioritised buffer."
        )
        assert self.num_batches >= 1, (
            f"Expected num_batches to be at least 1, got {self.num_batches}."
        )
        assert self.epsilon >= 0.0, (
            f"Expected epsilon to be at least 0, got {self.epsilon}."
        )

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
            scores = td_error(self.algorithm, algorithm_state, trajectory, score_key)
            priorities = jnp.maximum(scores, 0.0) + self.epsilon
            lox.log({"per/score": scores.mean(), "per/priority": priorities.mean()})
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
) -> tuple[Algorithm, Environment, PER]:
    return algorithm, environment, PER(algorithm, **hyperparameters)
