import math

import distrax
import jax
import jax.numpy as jnp
from flax import struct

from boonta.utils.typing import Array, Key


class Categorical(distrax.Categorical):
    def __init__(self, preferences: Array, temperature: float | Array = 1.0):
        greedy = jax.nn.one_hot(
            jnp.argmax(jax.nn.log_softmax(preferences), axis=-1),
            preferences.shape[-1],
            dtype=bool,
        )
        cooled = preferences / jnp.where(temperature > 0, temperature, 1.0)
        super().__init__(
            logits=jnp.where(temperature > 0, cooled, jnp.where(greedy, 0.0, -jnp.inf))
        )
        self.preferences = preferences

    def _sample_n(self, key: Key, n: int) -> Array:
        gumbel = jax.random.gumbel(key, (n, *self.logits.shape), self.logits.dtype)
        return jnp.argmax(self.logits + gumbel, axis=-1).astype(self._dtype)


@struct.dataclass
class ChunkedCategorical:
    hidden: Array
    table: Array
    temperature: float | Array
    dtype: jnp.dtype = struct.field(pytree_node=False)
    chunk_size: int = struct.field(pytree_node=False)

    def project(self, hidden: Array, temperature: float | Array) -> Categorical:
        logits = hidden.astype(self.dtype) @ self.table.astype(self.dtype).T
        return Categorical(logits.astype(jnp.float32), temperature)

    def chunked(self, fn, *values: Array) -> Array:
        *batch_shape, hidden_size = self.hidden.shape
        num_positions = math.prod(batch_shape)
        num_chunks = -(-num_positions // self.chunk_size)
        padding = num_chunks * self.chunk_size - num_positions

        def chunk(leaf):
            flat = jnp.reshape(
                leaf, (num_positions, *jnp.shape(leaf)[len(batch_shape) :])
            )
            padded = jnp.pad(flat, [(0, padding)] + [(0, 0)] * (flat.ndim - 1))
            return jnp.reshape(padded, (num_chunks, self.chunk_size, *flat.shape[1:]))

        temperature = jnp.broadcast_to(jnp.asarray(self.temperature), (*batch_shape, 1))

        @jax.checkpoint
        def body(inputs):
            hidden, temperature, *values = inputs
            return fn(self.project(hidden, temperature), *values)

        outputs = jax.lax.map(
            body, (chunk(self.hidden), chunk(temperature), *map(chunk, values))
        )
        return jnp.reshape(outputs, (num_chunks * self.chunk_size,))[
            :num_positions
        ].reshape(batch_shape)

    def materialize(self) -> Categorical:
        return self.project(self.hidden, self.temperature)

    @property
    def logits(self) -> Array:
        return self.materialize().logits

    @property
    def preferences(self) -> Array:
        return self.materialize().preferences

    def log_prob(self, value: Array) -> Array:
        return self.chunked(lambda dist, value: dist.log_prob(value), value)

    def entropy(self) -> Array:
        return self.chunked(lambda dist: dist.entropy())

    def sample(self, *, seed: Key, sample_shape=()) -> Array:
        return self.materialize().sample(seed=seed, sample_shape=sample_shape)

    def sample_and_log_prob(self, *, seed: Key, sample_shape=()) -> tuple[Array, Array]:
        return self.materialize().sample_and_log_prob(
            seed=seed, sample_shape=sample_shape
        )

    def mode(self) -> Array:
        return self.materialize().mode()

    def kl_divergence(self, other: "ChunkedCategorical") -> Array:
        *batch_shape, _ = self.hidden.shape
        temperature = jnp.broadcast_to(
            jnp.asarray(other.temperature), (*batch_shape, 1)
        )
        return self.chunked(
            lambda dist, hidden, temperature: dist.kl_divergence(
                other.project(hidden, temperature)
            ),
            other.hidden,
            temperature,
        )


class Independent(distrax.Independent):
    @property
    def logits(self) -> Array:
        return self.distribution.logits


def categorical(
    logits: Array, temperature: float | Array = 1.0, reinterpreted_batch_ndims: int = 0
) -> Categorical | Independent:
    distribution = Categorical(logits.astype(jnp.float32), temperature)
    if reinterpreted_batch_ndims:
        return Independent(distribution, reinterpreted_batch_ndims)
    return distribution


def epsilon_greedy(
    preferences: Array, temperature: float | Array = 1.0
) -> distrax.EpsilonGreedy:
    return distrax.EpsilonGreedy(
        preferences=preferences.astype(jnp.float32), epsilon=temperature
    )


def split(outputs: Array, temperature: float | Array) -> tuple[Array, Array]:
    mean, scale = jnp.split(outputs.astype(jnp.float32), 2, axis=-1)
    return mean, temperature * (jax.nn.softplus(scale) + 1e-3)


def gaussian(
    outputs: Array, temperature: float | Array = 1.0
) -> distrax.MultivariateNormalDiag:
    return distrax.MultivariateNormalDiag(*split(outputs, temperature))


def squashed_gaussian(
    outputs: Array, temperature: float | Array = 1.0
) -> distrax.Transformed:
    return distrax.Transformed(
        distrax.MultivariateNormalDiag(*split(outputs, temperature)),
        distrax.Block(distrax.Tanh(), 1),
    )
