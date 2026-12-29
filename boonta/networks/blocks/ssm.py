import jax
import jax.numpy as jnp
from flax import linen as nn

from boonta.utils import broadcast
from boonta.utils.typing import Array, Carry

from ..kernels import get_scan_implementation
from .block import Block


def binary_operator(
    lhs: tuple[Array, Array], rhs: tuple[Array, Array]
) -> tuple[Array, Array]:
    a_i, b_i = lhs
    a_j, b_j = rhs
    return a_j * a_i, a_j * b_i + b_j


class SSM(Block):
    def lift(self, x: Array) -> tuple[Array, Array]:
        raise NotImplementedError

    def readout(self, carries: Array, x: Array) -> Array:
        raise NotImplementedError

    @nn.compact
    def __call__(self, carry: Carry, inputs: Array, done: Array) -> tuple[Carry, Array]:
        batch_size, num_steps, *features = inputs.shape
        initial_carry = self.initialize_carry(
            jax.random.key(0), (batch_size, *features)
        )
        if carry is None:
            carry = initial_carry

        if num_steps == 1:
            a, b = self.lift(inputs)
        else:
            a, b = nn.remat(lambda module, x: module.lift(x))(self, inputs)
        scan_dtype = jnp.result_type(a, b)
        a, b = a.astype(scan_dtype), b.astype(scan_dtype)
        self.sow("intermediates", "a", a)
        self.sow("intermediates", "b", b)
        mask = broadcast(done, b)
        b = b + mask * a * jnp.expand_dims(initial_carry, 1).astype(scan_dtype)
        a = (1 - mask) * a

        if num_steps == 1:
            carries = (
                a.astype(jnp.float32) * jnp.expand_dims(carry.astype(jnp.float32), 1)
                + b.astype(jnp.float32)
            ).astype(scan_dtype)
        else:
            scan = get_scan_implementation()
            carries = scan(a, b, carry.astype(scan_dtype))
        self.sow("intermediates", "state", carries)
        return (
            jnp.take(carries, -1, axis=1).astype(carry.dtype),
            self.readout(carries, inputs),
        )
