from dataclasses import dataclass
from typing import Any

from flax import struct

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree

from ..algorithm import Algorithm


@struct.dataclass
class WrapperState:
    algorithm_state: Any

    def __getattr__(self, name):
        return getattr(self.algorithm_state, name)

    @property
    def unwrapped(self):
        return getattr(self.algorithm_state, "unwrapped", self.algorithm_state)


@dataclass
class Wrapper:
    algorithm: Algorithm

    def __getattr__(self, name):
        if name == "algorithm":
            raise AttributeError(name)
        return getattr(self.algorithm, name)

    def init(self, key: Key, timestep: Timestep) -> tuple[Any, PyTree]:
        return self.algorithm.init(key, timestep)

    def step(
        self, state, carry, key: Key, timestep: Timestep, temperature: float = 1.0
    ) -> tuple[Any, PyTree, Array, PyTree]:
        return self.algorithm.step(state, carry, key, timestep, temperature)

    def update(
        self, state, key: Key, trajectory: Trajectory
    ) -> tuple[Any, PyTree]:
        return self.algorithm.update(state, key, trajectory)

    @property
    def unwrapped(self):
        return getattr(self.algorithm, "unwrapped", self.algorithm)

    def unwrap(self, state) -> dict[str, tuple[Algorithm, PyTree]]:
        return {"": (self.algorithm, state.algorithm_state)}

    def wraps(self, cls: type) -> bool:
        algorithm = self.algorithm
        while isinstance(algorithm, Wrapper):
            if isinstance(algorithm, cls):
                return True
            algorithm = algorithm.algorithm
        return isinstance(algorithm, cls)
