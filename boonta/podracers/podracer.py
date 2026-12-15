from typing import Protocol, Self, TypeVar

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree
from boonta.utils.typing import EnvState

State = TypeVar("State")


class PodracerState(Protocol):
    @property
    def timestep(self) -> Timestep: ...

    @property
    def environment_state(self) -> EnvState: ...

    @property
    def carry(self) -> PyTree: ...

    @property
    def algorithm_state(self) -> PyTree: ...

    @property
    def pit_state(self) -> PyTree: ...

    @property
    def lap_state(self) -> PyTree: ...

    @property
    def step(self) -> Array: ...

    def replace(self, **changes) -> Self: ...


class Lap:
    def init(self, key: Key, state: PodracerState) -> PyTree:
        return None

    def __call__(self, key: Key, state: PodracerState) -> PodracerState:
        return state


class Pit(Lap):
    def update(
        self, state: PyTree, key: Key, trajectory: Trajectory, algorithm_state: PyTree
    ) -> PyTree:
        return state


def count_updates(num_steps: int, batch_size: int) -> int:
    """The whole updates of `batch_size` steps that fit in `num_steps`.

    A budget that is not a multiple of `batch_size` is rounded down, and the
    state's step counter reports the steps that actually ran.
    """
    num_updates = int(num_steps) // batch_size
    if num_updates < 1:
        raise ValueError(
            f"num_steps ({num_steps}) is less than one update ({batch_size} steps)"
        )
    return num_updates


def count_rollout_steps(num_steps: int, environment) -> int:
    """The steps each environment plays so that all of them play `num_steps` in total.

    One step of the batched environment counts `num_envs * num_agents` steps.
    A budget that is not a multiple of that is rounded down.
    """
    width = environment.num_envs * environment.num_agents
    length = int(num_steps) // width
    if length < 1:
        raise ValueError(
            f"num_steps ({num_steps}) is less than one step of every environment "
            f"({width} steps)"
        )
    return length


class Podracer(Protocol[State]):
    @property
    def batch_size(self) -> int: ...

    def init(self, key: Key) -> State: ...

    def train(self, state: State, key: Key, num_steps: int) -> tuple[State, PyTree]: ...

    def evaluate(
        self, state: State, key: Key, num_steps: int
    ) -> tuple[State, PyTree]: ...

    def close(self, state: State) -> State: ...
