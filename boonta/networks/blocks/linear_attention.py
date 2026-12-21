from typing import Any

import jax
from flax import linen as nn

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class LinearAttentionCellBase(nn.Module):
    def __call__(self, x: Array) -> Any:
        raise NotImplementedError

    def attend(
        self,
        carry: Carry,
        inputs: Any,
        done: Array,
        chunk_size: int = 64,
        implementation: str | None = None,
    ) -> tuple[Carry, Any]:
        raise NotImplementedError

    def output(self, attended: Any, inputs: Any, x: Array) -> Array:
        raise NotImplementedError

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        raise NotImplementedError


class LinearAttention(Block):
    cell: LinearAttentionCellBase
    chunk_size: int = 64
    implementation: str | None = None

    @nn.compact
    def __call__(
        self, carry: Carry, inputs: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array]:
        obs = inputs["obs"] if isinstance(inputs, dict) else inputs
        batch_size, _, *features = obs.shape
        if carry is None:
            carry = self.cell.initialize_carry(
                jax.random.key(0), (batch_size, *features)
            )
        projected = nn.remat(lambda cell, x: cell(x))(self.cell, inputs)
        carry, attended = self.cell.attend(
            carry,
            projected,
            done,
            chunk_size=self.chunk_size,
            implementation=self.implementation,
        )
        return carry, self.cell.output(attended, projected, inputs)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.cell.initialize_carry(key, input_shape)
