from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flashbax.buffers.prioritised_trajectory_buffer import PrioritisedTrajectoryBuffer

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.podracers.podracer import Pit
from boonta.utils import Array, Key, PyTree, conditional_update
from boonta.utils.typing import Environment


@dataclass
class PER(Pit):
    buffer: PrioritisedTrajectoryBuffer
    score: Callable[[PyTree, Trajectory, Key], Array]
    num_batches: int = 1
    epsilon: float = 1e-6

    def __post_init__(self):
        assert isinstance(self.buffer, PrioritisedTrajectoryBuffer), (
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
        buffer_state = algorithm_state.buffer_state

        def refresh(buffer_state, key):
            sample_key, score_key = jax.random.split(key)
            batch = self.buffer.sample(buffer_state, sample_key)
            timesteps, actions, aux = jax.tree.map(
                lambda leaf: jnp.swapaxes(leaf, 0, 1),
                batch.experience,
            )
            trajectory = Trajectory(
                timesteps=timesteps,
                actions=jax.tree.map(lambda leaf: leaf[:-1], actions),
                aux=jax.tree.map(lambda leaf: leaf[:-1], aux),
            )
            scores = self.score(algorithm_state, trajectory, score_key)
            priorities = jnp.maximum(scores, 0.0) + self.epsilon
            lox.log({"per/score": scores.mean(), "per/priority": priorities.mean()})
            return (
                self.buffer.set_priorities(buffer_state, batch.indices, priorities),
                None,
            )

        keys = jax.random.split(key, self.num_batches)
        updated, _ = jax.lax.scan(refresh, buffer_state, keys)
        buffer_state = conditional_update(
            updated, buffer_state, self.buffer.can_sample(buffer_state)
        )
        return state.replace(
            algorithm_state=algorithm_state.replace(buffer_state=buffer_state)
        )


def make(
    algorithm: Algorithm, environment: Environment, **hyperparameters
) -> tuple[Algorithm, Environment, PER]:
    return algorithm, environment, PER(algorithm.buffer, **hyperparameters)
