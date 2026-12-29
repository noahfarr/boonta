from typing import Protocol, Self, TypeVar

import jax.numpy as jnp
from flax import struct

from boonta import Timestep, Trajectory
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class BufferState:
    timesteps: Timestep
    actions: PyTree
    aux: PyTree
    index: Array
    size: Array
    priorities: Array | None = None
    block_sums: Array | None = None
    max_priority: Array | None = None

    def clear(self, mask: Array) -> Self:
        cleared = self.replace(
            index=jnp.where(mask, jnp.zeros_like(self.index), self.index),
            size=jnp.where(mask, jnp.zeros_like(self.size), self.size),
        )
        if self.priorities is None:
            return cleared
        count, *_ = mask.shape
        row_mask = mask.reshape((count, *(1,) * (self.priorities.ndim - 1)))
        return cleared.replace(
            priorities=jnp.where(
                row_mask, jnp.zeros_like(self.priorities), self.priorities
            ),
            block_sums=jnp.where(
                row_mask, jnp.zeros_like(self.block_sums), self.block_sums
            ),
            max_priority=jnp.where(
                mask, jnp.ones_like(self.max_priority), self.max_priority
            ),
        )


@struct.dataclass(frozen=True)
class Sample:
    trajectory: Trajectory
    indices: Array
    probabilities: Array | None = None


State = TypeVar("State", bound=BufferState)


class Buffer(Protocol[State]):
    def init(self, timestep: Timestep, action: PyTree, aux: PyTree = None) -> State: ...

    def add(self, state: State, trajectory: Trajectory) -> State: ...

    def sample(self, state: State, key: Key) -> Sample: ...

    def can_sample(self, state: State) -> Array: ...


def importance_weights(probabilities: Array, size: int, beta: float = 0.4) -> Array:
    weights = (size * jnp.maximum(probabilities, 1e-10)) ** (-beta)
    return weights / jnp.maximum(weights.max(), 1e-10)
