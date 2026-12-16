import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array


class Embed(nn.Embed):
    def __call__(self, inputs: Array) -> Array:
        if not jnp.issubdtype(inputs.dtype, jnp.integer):
            raise ValueError("Input type must be an integer or unsigned integer.")
        embeddings = jnp.take(self.embedding, inputs, axis=0)
        return embeddings.astype(self.dtype or embeddings.dtype)
