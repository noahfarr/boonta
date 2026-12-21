import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Dtype, Key

from .block import Block


class Highway(Block):
    blocks: Block
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array | dict[str, Array]]:
        is_dict = isinstance(x, dict)
        obs = x["obs"] if is_dict else x
        *_, features = obs.shape
        gate = nn.sigmoid(
            nn.Dense(
                features,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
            )(obs)
        )
        skip = x
        carry, y = self.blocks(carry, x, done)
        if is_dict:
            out = y["obs"] if isinstance(y, dict) else y
            return carry, {**skip, "obs": gate * out + (1 - gate) * obs}
        return carry, gate * y + (1 - gate) * skip

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.blocks.initialize_carry(key, input_shape)
