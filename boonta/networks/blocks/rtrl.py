import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct

from boonta.utils.typing import Array, Carry, Key, PyTree

from .block import Block


@struct.dataclass
class RTRLCarry:
    state: Carry
    influence: tuple[PyTree, ...]


def _inject(params: PyTree, carry: RTRLCarry) -> Carry:
    def contribute(leaf: Array, influence: PyTree) -> Array:
        batch_size, features = leaf.shape

        def contract(influence: Array, param: Array) -> Array:
            change = param - jax.lax.stop_gradient(param)
            return jnp.einsum(
                "bpf,pf->bf",
                influence.reshape(batch_size, -1, features),
                change.reshape(-1, features),
            )

        contributions = jax.tree.leaves(jax.tree.map(contract, influence, params))
        return leaf + sum(contributions).astype(leaf.dtype)

    carry = jax.lax.stop_gradient(carry)
    leaves, treedef = jax.tree.flatten(carry.state)
    return treedef.unflatten(map(contribute, leaves, carry.influence))


def _advance(
    block: Block, variables: PyTree, carry: RTRLCarry, x: Array, done: Array
) -> tuple[PyTree, ...]:
    def run(params: PyTree, state: Carry) -> Carry:
        state, x_, done_ = jax.tree.map(
            lambda leaf: jnp.expand_dims(leaf, 0), (state, x, done)
        )
        state, _ = block.apply({**variables, "params": params}, state, x_, done_)
        return jax.tree.map(lambda leaf: jnp.squeeze(leaf, 0), state)

    state, vjp = jax.vjp(run, variables["params"], carry.state)
    leaves, treedef = jax.tree.flatten(state)

    def propagate(component: int) -> PyTree:
        cotangent = treedef.unflatten(
            jnp.full_like(leaf, index == component) for index, leaf in enumerate(leaves)
        )
        influence, decays = vjp(cotangent)
        for decay, previous in zip(
            jax.tree.leaves(decays), carry.influence, strict=True
        ):
            influence = jax.tree.map(
                lambda new, old, decay=decay: new + decay.astype(old.dtype) * old,
                influence,
                previous,
            )
        return influence

    return tuple(propagate(component) for component in range(len(leaves)))


class RTRL(Block):
    block: Block

    @nn.compact
    def __call__(
        self, carry: RTRLCarry | None, x: Array, done: Array
    ) -> tuple[RTRLCarry, Array]:
        batch_size, _, width = x.shape
        if carry is None:
            carry = self.initialize_carry(jax.random.key(0), (batch_size, width))

        *_, features = jax.tree.leaves(carry.state)[0].shape
        if width != features:
            raise ValueError(
                f"RTRL needs inputs as wide as its block's state, but got inputs of "
                f"width {width} for a state of width {features}."
            )

        if self.is_initializing():
            state, y = self.block(carry.state, x, done)
            return carry.replace(state=state), y

        block, variables = self.block.unbind()
        state, y = self.block(_inject(variables["params"], carry), x, done)
        influence = jax.vmap(_advance, in_axes=(None, None, 0, 0, 0))(
            block, *jax.lax.stop_gradient((variables, carry, x)), done
        )
        return RTRLCarry(state=state, influence=influence), y

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> RTRLCarry:
        *batch_size, _ = input_shape
        state = self.block.initialize_carry(key, input_shape)
        leaves = jax.tree.leaves(state)
        *_, features = leaves[0].shape
        variables = jax.eval_shape(
            self.block.clone(parent=None).init,
            key,
            None,
            jnp.zeros((1, 1, features)),
            jnp.zeros((1, 1), bool),
        )

        def blank(param: Array) -> Array:
            *_, units = param.shape
            if units != features:
                raise ValueError(
                    f"RTRL needs the last axis of every parameter to index the "
                    f"{features} units of its block, but got a shape of {param.shape}."
                )
            return jnp.zeros((*batch_size, *param.shape), param.dtype)

        influence = tuple(jax.tree.map(blank, variables["params"]) for _ in leaves)
        return RTRLCarry(state=state, influence=influence)
