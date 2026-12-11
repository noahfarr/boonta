from typing import Any

from boonta.utils import Array, Key, PyTree

from .vectorize import Vectorize


class Batched(Vectorize):
    def init(self, key: Key) -> tuple[PyTree, Any]:
        return self._env.init(key)

    def step(self, key: Key, state: PyTree, action: Array) -> tuple[PyTree, Any]:
        return self._env.step(key, state, action)

    def action_mask(self, state: PyTree) -> Array | None:
        return self._env.action_mask(state)

    def observe(self, state: PyTree) -> PyTree:
        return self._env.observe(state)

    def close(self, state: PyTree) -> None:
        self._env.close(state)
