import jax
from flax import struct

from boonta.utils.typing import Array, PyTree

from .timestep import Timestep


@struct.dataclass(frozen=True)
class Trajectory:
    timesteps: Timestep
    actions: PyTree
    aux: PyTree
    initial_carry: PyTree = None
    carry: PyTree = None

    @property
    def observations(self) -> PyTree:
        return jax.tree.map(lambda leaf: leaf[:-1], self.timesteps.obs)

    @property
    def next_observations(self) -> PyTree:
        return jax.tree.map(lambda leaf: leaf[1:], self.timesteps.obs)

    @property
    def rewards(self) -> Array:
        return self.timesteps.reward[1:]

    @property
    def terminations(self) -> Array:
        return self.timesteps.terminated[1:]

    @property
    def truncations(self) -> Array:
        return self.timesteps.truncated[1:]

    @property
    def dones(self) -> Array:
        return self.timesteps.done[:-1]

    @property
    def next_dones(self) -> Array:
        return self.timesteps.done[1:]

    @property
    def timestep(self) -> Timestep:
        return jax.tree.map(lambda leaf: leaf[-1], self.timesteps)
