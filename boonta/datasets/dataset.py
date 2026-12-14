from typing import Protocol

from boonta.utils import Key, Trajectory
from boonta.utils.typing import PyTree

DatasetState = PyTree


class Dataset(Protocol):
    def init(self) -> DatasetState: ...

    def update(
        self, state: DatasetState, key: Key, sharding: PyTree
    ) -> DatasetState: ...

    def sample(
        self, state: DatasetState, key: Key, batch_shape: tuple[int, ...]
    ) -> tuple[DatasetState, Trajectory]: ...

    def close(self) -> None: ...
