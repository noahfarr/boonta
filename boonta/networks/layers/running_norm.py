import math

import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, PyTree


def deviation(statistics: PyTree, epsilon: float) -> Array:
    """The running standard deviation that a RunningNorm's statistics divide by."""
    count = statistics["count"]
    variance = jnp.where(count > 0, statistics["m2"] / jnp.maximum(count, 1.0), 1.0)
    return jnp.sqrt(variance + epsilon)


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
        normalized = (x - mean.value) / deviation(
            {"m2": m2.value, "count": count.value}, self.epsilon
        )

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
