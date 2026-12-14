import jax
import jax.numpy as jnp
from flax import struct

from .axis import add_time_axis, remove_time_axis
from .typing import Array, PyTree


def take_seat(tree: PyTree, index: int | Array, axis: int = 1) -> PyTree:
    def select(leaf):
        if jnp.ndim(index) == 0:
            return jnp.take(leaf, index, axis=axis)
        return leaf[jnp.arange(leaf.shape[0]), index]

    return jax.tree.map(select, tree)


def join_seats(first: PyTree, second: PyTree, seats: int | Array) -> PyTree:
    if isinstance(seats, int):
        order = (first, second) if seats == 0 else (second, first)
        return jax.tree.map(lambda a, b: jnp.stack((a, b), axis=1), *order)

    def merge(a, b):
        mask = (jnp.arange(2) == seats[:, None]).reshape(
            (seats.shape[0], 2, *(1,) * (a.ndim - 1))
        )
        return jnp.where(mask, a[:, None], b[:, None])

    return jax.tree.map(merge, first, second)


@struct.dataclass(frozen=True)
class Timestep:
    obs: PyTree
    action: Array | None = None
    reward: Array | None = None
    terminated: Array | None = None
    truncated: Array | None = None
    info: PyTree | None = None

    @property
    def done(self) -> Array:
        return self.terminated | self.truncated

    def seat(self, index: int | Array, axis: int = 1) -> "Timestep":
        return self.replace(
            obs=take_seat(self.obs, index, axis=axis),
            action=take_seat(self.action, index, axis=axis),
            reward=take_seat(self.reward, index, axis=axis),
            terminated=take_seat(self.terminated, index, axis=axis),
            truncated=take_seat(self.truncated, index, axis=axis),
        )

    def to_sequence(self) -> "Timestep":
        return jax.tree.map(add_time_axis, self)

    def from_sequence(self) -> "Timestep":
        return jax.tree.map(remove_time_axis, self)

    def __iter__(self):
        return iter(
            (
                self.obs,
                self.action,
                self.reward,
                self.terminated,
                self.truncated,
                self.info,
            )
        )
