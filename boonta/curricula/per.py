from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox

from boonta import Trajectory
from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers import Wrapper
from boonta.buffers import ReplayBuffer
from boonta.podracers.podracer import Pit
from boonta.utils import Key, conditional_update
from boonta.utils.typing import Environment


@dataclass
class PER(Wrapper):
    epsilon: float = 1e-6

    def __post_init__(self):
        assert (
            isinstance(self.algorithm.buffer, ReplayBuffer)
            and self.algorithm.buffer.weighted
        ), "PER requires an algorithm with a weighted buffer (set priority_exponent)."
        assert self.epsilon >= 0.0, (
            f"Expected epsilon to be at least 0, got {self.epsilon}."
        )

    def unwrap(self, state):
        return {"": (self.algorithm, state)}

    def update(self, state, key: Key, trajectory: Trajectory):
        state, aux = self.algorithm.update(state, key, trajectory)
        indices, scores = aux["batch"].indices, aux["td_error"]
        priorities = jnp.maximum(scores, 0.0) + self.epsilon
        lox.log({"per/score": scores.mean(), "per/priority": priorities.mean()})

        def refresh(buffer_state, step):
            batch_indices, batch_priorities = step
            return (
                self.algorithm.buffer.set_priorities(
                    buffer_state, batch_indices, batch_priorities
                ),
                None,
            )

        next_buffer_state, _ = jax.lax.scan(
            refresh, state.buffer_state, (indices, priorities)
        )
        buffer_state = conditional_update(
            next_buffer_state,
            state.buffer_state,
            self.algorithm.buffer.can_sample(state.buffer_state),
        )
        return state.replace(buffer_state=buffer_state), aux


def make(
    algorithm: Algorithm, environment: Environment, **hyperparameters
) -> tuple[PER, Environment, Pit]:
    return PER(algorithm, **hyperparameters), environment, Pit()
