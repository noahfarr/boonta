import flax.linen as nn
import jax

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class Sliced(Block):
    block: Block
    size: int

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array, done: Array, **kwargs: Array
    ) -> tuple[Carry, Array]:
        batch_size, *_ = done.shape
        if batch_size <= self.size:
            return self.block(carry, x, done, **kwargs)
        if batch_size % self.size:
            raise ValueError(
                f"Sliced needs a batch divisible by its size, but got {batch_size} "
                f"rows in slices of {self.size}."
            )
        num_slices = batch_size // self.size

        def body(block, _, inputs):
            carry, x, done, kwargs = inputs
            return None, block(carry, x, done, **kwargs)

        _, outputs = nn.scan(
            nn.remat(body),
            variable_broadcast=True,
            split_rngs={"params": False},
            length=num_slices,
        )(
            self.block,
            None,
            jax.tree.map(
                lambda leaf: leaf.reshape(num_slices, self.size, *leaf.shape[1:]),
                (carry, x, done, kwargs),
            ),
        )
        return jax.tree.map(
            lambda leaf: leaf.reshape(batch_size, *leaf.shape[2:]), outputs
        )

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.block.initialize_carry(key, input_shape)
