from typing import Protocol, Self, TypeVar

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree


class AlgorithmState(Protocol):
    def replace(self, **changes) -> Self: ...


State = TypeVar("State", bound=AlgorithmState)


class Algorithm(Protocol[State]):
    def init(self, key: Key, timestep: Timestep) -> tuple[State, PyTree]: ...

    def step(
        self,
        state: State,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[State, PyTree, Array, PyTree]: ...

    def update(
        self, state: State, key: Key, trajectory: Trajectory
    ) -> tuple[State, PyTree]: ...
