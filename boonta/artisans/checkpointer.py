import operator
from collections.abc import Callable, Sequence

import numpy as np

from boonta.utils import filter_tree

from .artifact import Checkpoint


class Checkpointer:

    name = "model"

    def __init__(
        self,
        score: Callable | None = None,
        fields: Sequence[str] = ("algorithm_state", "step"),
    ):
        self.score = score or operator.methodcaller("get", "episode_statistics/episode_return")
        self.fields = tuple(fields)

    def craft(self, key, podracer, state, logs) -> Checkpoint:
        parts = filter_tree(state, self.fields)
        returns = self.score(logs) if logs else None
        if returns is None:
            return Checkpoint(self.name, parts)
        return Checkpoint(self.name, parts, float(np.nanmean(returns)))
