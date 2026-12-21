from typing import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils import broadcast
from boonta.utils.typing import Array, Carry, Key


class Block(nn.Module):
    def __call__(self, carry: Carry, x: Array, done: Array) -> tuple[Carry, Array]:
        raise NotImplementedError

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        raise NotImplementedError


def broadcast_carry(carry: Carry, length: int) -> Carry:
    if carry is None:
        carry = [None] * length
    return carry


def reset_carry(done: Array, carry: Carry, initial_carry: Carry) -> Carry:
    return jax.tree.map(
        lambda initial, leaf: jnp.where(broadcast(done, leaf), initial, leaf),
        initial_carry,
        carry,
    )


def rnn_scan(
    module: nn.Module,
    step_fn: Callable[[nn.Module, Carry, Array], tuple[Carry, Array]],
    carry: Carry,
    inputs: Array,
    done: Array,
    initial_carry: Carry,
    unroll: int = 8,
) -> tuple[Carry, Array]:
    if carry is None:
        carry = initial_carry

    def scan_fn(module, carry, step_inputs):
        x, d = step_inputs
        carry = reset_carry(d, carry, initial_carry)
        carry, y = step_fn(module, carry, x)
        module.sow("intermediates", "state", carry)
        return carry, y

    scan = nn.scan(
        scan_fn,
        variable_axes={"intermediates": 1},
        variable_broadcast="params",
        split_rngs={"params": False},
        in_axes=1,
        out_axes=1,
        unroll=unroll,
    )
    return scan(module, carry, (inputs, done))
