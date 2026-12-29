import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array, Dtype, Key

from .ssm import SSM


class MinGRU(SSM):
    features: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()

    def lift(self, x: Array) -> tuple[Array, Array]:
        gate, candidate = jnp.split(
            nn.Dense(
                2 * self.features,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                name="projection",
            )(x),
            2,
            axis=-1,
        )
        z = nn.sigmoid(gate)
        return 1 - z, z * jnp.where(
            candidate >= 0, candidate + 0.5, nn.sigmoid(candidate)
        )

    def readout(self, carries: Array, x: Array) -> Array:
        return jnp.asarray(carries, self.dtype)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Array:
        *batch_size, _ = input_shape
        return jnp.zeros((*batch_size, self.features))
