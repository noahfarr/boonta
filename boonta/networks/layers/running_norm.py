import math

import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array


class RunningNorm(nn.Module):
    epsilon: float = 1e-8
    ndim: int = 1

    @nn.compact
    def __call__(self, x: Array) -> Array:
        reduce = tuple(range(x.ndim - self.ndim))
        shape = x.shape[len(reduce) :]

        mean = self.variable("batch_stats", "mean", jnp.zeros, shape, jnp.float32)
        m2 = self.variable("batch_stats", "m2", jnp.zeros, shape, jnp.float32)
        count = self.variable("batch_stats", "count", jnp.zeros, (), jnp.float32)

        x = x.astype(jnp.float32)
        variance = jnp.where(
            count.value > 0, m2.value / jnp.maximum(count.value, 1.0), 1.0
        )
        normalized = (x - mean.value) / jnp.sqrt(variance + self.epsilon)

        if self.is_mutable_collection("batch_stats") and not self.is_initializing():
            batch = jax.lax.stop_gradient(x)
            batch_count = float(math.prod(x.shape[: len(reduce)]))
            batch_mean = jnp.mean(batch, axis=reduce)
            batch_m2 = jnp.sum((batch - batch_mean) ** 2, axis=reduce)
            new_count = count.value + batch_count
            delta = batch_mean - mean.value
            mean.value = mean.value + delta * (batch_count / new_count)
            m2.value = (
                m2.value + batch_m2 + delta**2 * (count.value * batch_count / new_count)
            )
            count.value = new_count

        return normalized
