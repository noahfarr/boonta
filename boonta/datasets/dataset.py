from typing import Protocol

from boonta import Trajectory
from boonta.utils import Key
from boonta.utils.typing import PyTree

DatasetState = PyTree


class Dataset(Protocol):
    length: int

    def init(self) -> DatasetState: ...

    def update(
        self, state: DatasetState, key: Key, sharding: PyTree
    ) -> DatasetState: ...

    def sample(
        self, state: DatasetState, key: Key, num_samples: int
    ) -> tuple[DatasetState, Trajectory]: ...

    def close(self) -> None: ...
