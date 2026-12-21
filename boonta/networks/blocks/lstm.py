import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Dtype, Key

from ..kernels import rnn_scan
from .block import Block


class LSTM(Block):
    features: int
    unroll: int = 8
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def step(self, carry: Carry, x: Array) -> tuple[Carry, Array]:
        return nn.OptimizedLSTMCell(
            features=self.features,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="cell",
        )(carry, x)

    @nn.compact
    def __call__(self, carry: Carry, inputs: Array, done: Array) -> tuple[Carry, Array]:
        batch_size, _, *features = inputs.shape
        initial_carry = self.initialize_carry(
            jax.random.key(0), (batch_size, *features)
        )
        return rnn_scan(
            self,
            lambda module, c, x: module.step(c, x),
            carry,
            inputs,
            done,
            initial_carry,
            unroll=self.unroll,
        )

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        *batch_size, _ = input_shape
        return nn.OptimizedLSTMCell(features=self.features).initialize_carry(
            key, (*batch_size, self.features)
        )
