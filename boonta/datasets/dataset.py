from typing import Protocol

from boonta import Trajectory
from boonta.utils import Key


class Dataset(Protocol):
    length: int
    size: int | None

    def sample(self, key: Key, num_samples: int) -> Trajectory: ...

    def close(self) -> None: ...
