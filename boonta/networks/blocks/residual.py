import flax.linen as nn

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class Residual(Block):
    blocks: Block

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array | dict[str, Array]]:
        skip = x
        carry, y = self.blocks(carry, x, done)
        if isinstance(skip, dict):
            delta = y["obs"] if isinstance(y, dict) else y
            return carry, {**skip, "obs": skip["obs"] + delta}
        return carry, skip + y

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.blocks.initialize_carry(key, input_shape)
