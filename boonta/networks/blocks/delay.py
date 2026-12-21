import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Key

from .block import Block


class Delay(Block):
    features: int
    key: str = "state"

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array | dict[str, Array]]:
        if not isinstance(x, dict):
            return carry, x
        obs = x["obs"]
        if carry is None:
            batch_size, *_ = obs.shape
            carry = self.initialize_carry(
                jax.random.key(0), (batch_size, self.features)
            )
        delayed = jnp.concatenate(
            [carry[:, None, :].astype(obs.dtype), obs[:, :-1, :]], axis=1
        )
        delayed = jnp.where(done.astype(bool)[:, :, None], 0.0, delayed)
        next_carry = obs[:, -1, :].astype(carry.dtype)
        return next_carry, {**x, self.key: delayed}

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Array:
        *batch_size, _ = input_shape
        return jnp.zeros((*batch_size, self.features), dtype=jnp.float32)
