import jax
import jax.numpy as jnp
from flax import linen as nn

from boonta.utils import broadcast
from boonta.utils.typing import Array, Carry, Dtype, Key

from .block import Block


def reset_carry(done: Array, carry: Carry, initial_carry: Carry) -> Carry:
    return jax.tree.map(
        lambda initial, leaf: jnp.where(broadcast(done, leaf), initial, leaf),
        initial_carry,
        carry,
    )


class RNN(Block):
    features: int
    unroll: int = 8

    def step(self, carry: Carry, x: Array) -> tuple[Carry, Array]:
        raise NotImplementedError

    @nn.compact
    def __call__(
        self, carry: Carry, inputs: Array | dict[str, Array], done: Array
    ) -> tuple[Carry, Array]:
        if isinstance(inputs, dict):
            inputs = jnp.concatenate([inputs["obs"], inputs["action"]], axis=-1)
        batch_size, _sequence_length, *features = inputs.shape
        initial_carry = self.initialize_carry(
            jax.random.key(0), (batch_size, *features)
        )
        if carry is None:
            carry = initial_carry

        def scan_fn(module, carry, inputs):
            features, done = inputs
            carry = reset_carry(done, carry, initial_carry)
            carry, y = module.step(carry, features)
            module.sow("intermediates", "state", carry)
            return carry, y

        scan = nn.scan(
            scan_fn,
            variable_axes={"intermediates": 1},
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=1,
            out_axes=1,
            unroll=self.unroll,
        )
        return scan(self, carry, (inputs, done))


class GRU(RNN):
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def step(self, carry: Carry, x: Array) -> tuple[Carry, Array]:
        return nn.GRUCell(
            features=self.features,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="cell",
        )(carry, x)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        *batch_size, _ = input_shape
        return nn.GRUCell(features=self.features).initialize_carry(
            key, (*batch_size, self.features)
        )


class LSTM(RNN):
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    def step(self, carry: Carry, x: Array) -> tuple[Carry, Array]:
        return nn.OptimizedLSTMCell(
            features=self.features,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="cell",
        )(carry, x)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        *batch_size, _ = input_shape
        return nn.OptimizedLSTMCell(features=self.features).initialize_carry(
            key, (*batch_size, self.features)
        )
