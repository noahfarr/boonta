from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Dtype, Key

from ..kernels import linear_scan
from .block import Block


class MinGRU(Block):
    features: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()

    def project(self, x: Array) -> tuple[Array, Array]:
        dense = partial(
            nn.Dense,
            self.features,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        z = nn.sigmoid(dense(name="update_gate")(x))

        x = dense(name="candidate")(x)
        return 1 - z, z * jnp.where(x >= 0, x + 0.5, nn.sigmoid(x))

    @nn.compact
    def __call__(self, carry: Carry, inputs: Array, done: Array) -> tuple[Carry, Array]:
        batch_size, _, *features = inputs.shape
        initial_carry = self.initialize_carry(
            jax.random.key(0), (batch_size, *features)
        )
        a, b = nn.remat(lambda module, x: module.project(x))(self, inputs)
        self.sow("intermediates", "retention", a)
        self.sow("intermediates", "write", b)
        carry, carries = linear_scan(a, b, carry, done, initial_carry)
        self.sow("intermediates", "state", carries)
        return carry, jnp.asarray(carries, self.dtype)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Array:
        *batch_size, _ = input_shape
        return jnp.zeros((*batch_size, self.features))
