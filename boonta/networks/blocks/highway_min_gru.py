import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Dtype, Key

from ..kernels import get_min_gru_implementation
from .block import Block


class HighwayMinGRU(Block):
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, carry: Carry, x: Array, done: Array) -> tuple[Carry, Array]:
        batch_size, _, features = x.shape
        if carry is None:
            carry = self.initialize_carry(jax.random.key(0), (batch_size, features))
        mixed = nn.Dense(
            3 * features,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )(x)
        last, x = get_min_gru_implementation()(mixed, x, done, carry)
        return last.astype(carry.dtype), x

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return jnp.zeros(input_shape)
