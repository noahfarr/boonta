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


class RTRL(Block):
    block: Block

    @nn.compact
    def __call__(
        self, carry: RTRLCarry | None, x: Array, done: Array
    ) -> tuple[RTRLCarry, Array]:
        batch_size, _, width = x.shape
        if carry is None:
            carry = self.initialize_carry(jax.random.key(0), (batch_size, width))

        leaf, *_ = jax.tree.leaves(carry.state)
        *_, features = leaf.shape
        if width != features:
            raise ValueError(
                f"RTRL needs inputs as wide as its block's state, but got inputs of "
                f"width {width} for a state of width {features}."
            )

        if self.is_initializing():
            state, y = self.block(carry.state, x, done)
            return carry.replace(state=state), y

        state, y = self.block(self.inject_influence(carry), x, done)
        influence = self.propagate_influence(carry, x, done)
        return RTRLCarry(state=state, influence=influence), y

    @nn.nowrap
    def inject_influence(self, carry: RTRLCarry) -> Carry:
        params = self.block.variables["params"]
        carry = jax.lax.stop_gradient(carry)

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

        leaves, treedef = jax.tree.flatten(carry.state)
        return treedef.unflatten(map(contribute, leaves, carry.influence))

    @nn.nowrap
    def propagate_influence(
        self, carry: RTRLCarry, x: Array, done: Array
    ) -> tuple[PyTree, ...]:
        block, variables = self.block.unbind()
        variables, carry, x = jax.lax.stop_gradient((variables, carry, x))

        def propagate(carry: RTRLCarry, x: Array, done: Array) -> tuple[PyTree, ...]:
            def run(params: PyTree, state: Carry) -> Carry:
                inputs = jax.tree.map(
                    lambda leaf: jnp.expand_dims(leaf, 0), (state, x, done)
                )
                state, _ = block.apply({**variables, "params": params}, *inputs)
                return jax.tree.map(lambda leaf: jnp.squeeze(leaf, 0), state)

            state, vjp = jax.vjp(run, variables["params"], carry.state)
            leaves, treedef = jax.tree.flatten(state)

            def differentiate(component: int) -> PyTree:
                influence, decays = vjp(
                    treedef.unflatten(
                        jnp.full_like(leaf, index == component)
                        for index, leaf in enumerate(leaves)
                    )
                )
                for decay, previous in zip(
                    jax.tree.leaves(decays), carry.influence, strict=True
                ):
                    *_, features = decay.shape

                    def propagate_leaf(current, prior, decay=decay, features=features):
                        *input_axes, _ = prior.shape
                        decayed = decay.astype(prior.dtype) * prior.reshape(
                            *input_axes, -1, features
                        )
                        return current + decayed.reshape(prior.shape)

                    influence = jax.tree.map(propagate_leaf, influence, previous)
                return influence

            return tuple(differentiate(component) for component in range(len(leaves)))

        return jax.vmap(propagate)(carry, x, done)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> RTRLCarry:
        *batch_size, _ = input_shape
        state = self.block.initialize_carry(key, input_shape)
        leaves = jax.tree.leaves(state)
        leaf, *_ = leaves
        *_, features = leaf.shape
        variables = jax.eval_shape(
            self.block.clone(parent=None).init,
            key,
            None,
            jnp.zeros((1, 1, features)),
            jnp.zeros((1, 1), bool),
        )

        def initialize_influence(param: Array) -> Array:
            *_, units = param.shape
            if units % features:
                raise ValueError(
                    f"RTRL needs the last axis of every parameter to index the "
                    f"{features} units of its block, but got a shape of {param.shape}."
                )
            return jnp.zeros((*batch_size, *param.shape), param.dtype)

        influence = tuple(
            jax.tree.map(initialize_influence, variables["params"]) for _ in leaves
        )
        return RTRLCarry(state=state, influence=influence)
