import flax.linen as nn
import jax

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class Microbatched(Block):
    block: Block
    microbatch_size: int

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array, done: Array, **kwargs: Array
    ) -> tuple[Carry, Array]:
        batch_size, *_ = done.shape
        if batch_size <= self.microbatch_size:
            return self.block(carry, x, done, **kwargs)
        if batch_size % self.microbatch_size:
            raise ValueError(
                f"Microbatched needs a batch divisible by its microbatch size, but got "
                f"{batch_size} rows in microbatches of {self.microbatch_size}."
            )
        num_microbatches = batch_size // self.microbatch_size

        def body(block, _, inputs):
            carry, x, done, kwargs = inputs
            return None, block(carry, x, done, **kwargs)

        _, outputs = nn.scan(
            nn.remat(body),
            variable_broadcast=True,
            split_rngs={"params": False},
            length=num_microbatches,
        )(
            self.block,
            None,
            jax.tree.map(
                lambda leaf: leaf.reshape(
                    num_microbatches, self.microbatch_size, *leaf.shape[1:]
                ),
                (carry, x, done, kwargs),
            ),
        )
        return jax.tree.map(
            lambda leaf: leaf.reshape(batch_size, *leaf.shape[2:]), outputs
        )

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.block.initialize_carry(key, input_shape)
