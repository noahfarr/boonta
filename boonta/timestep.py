import jax
from flax import struct

from boonta.utils.axis import add_time_axis, remove_time_axis
from boonta.utils.typing import Array, PyTree


@struct.dataclass(frozen=True)
class Timestep:
    obs: PyTree
    reward: Array | None = None
    terminated: Array | None = None
    truncated: Array | None = None
    info: PyTree | None = None

    @property
    def done(self) -> Array:
        return self.terminated | self.truncated

    def to_sequence(self) -> "Timestep":
        return jax.tree.map(add_time_axis, self)

    def from_sequence(self) -> "Timestep":
        return jax.tree.map(remove_time_axis, self)
