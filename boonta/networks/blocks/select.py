import flax.linen as nn

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class Select(Block):
    key: str = "obs"

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array]:
        return None, x[self.key] if isinstance(x, dict) else x

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return None
