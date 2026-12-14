import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from boonta.utils import filter_tree

from .artifact import Artifact


@dataclass(frozen=True)
class Checkpoint(Artifact):
    name: str = "model"
    data: Any = None
    score: float | Callable = float("-inf")
    fields: Sequence[str] = ("algorithm_state", "step")

    def __call__(self, key, podracer, state, logs) -> "Checkpoint":
        parts = filter_tree(state, self.fields)
        scorer = (
            self.score
            if callable(self.score)
            else operator.methodcaller("get", "episode_statistics/episode_return")
        )
        returns = scorer(logs) if logs else None
        score = float(np.nanmean(returns)) if returns is not None else float("-inf")
        return Checkpoint(self.name, parts, score, self.fields)
