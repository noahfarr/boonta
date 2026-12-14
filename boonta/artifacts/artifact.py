from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Artifact:
    name: str
    data: Any = None

    def __call__(self, key, podracer, state, logs) -> "Artifact":
        raise NotImplementedError


@dataclass(frozen=True)
class Text(Artifact):
    pass


@dataclass(frozen=True)
class Metrics(Artifact):
    pass
