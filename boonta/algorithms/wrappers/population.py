from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P
from boonta.utils import (
    Array,
    Key,
    PyTree,
    Timestep,
    Transition,
    canonicalize_dtype,
    get_partition_spec,
)
from boonta.utils.typing import BufferState

from .wrapper import Wrapper


def _split(tree: PyTree, count: int, axis: int = 0) -> PyTree:
    def cut(leaf):
        if leaf.ndim <= axis:
            return leaf
        shape = leaf.shape
        return leaf.reshape(
            *shape[:axis], shape[axis] // count, count, *shape[axis + 1 :]
        )

    return jax.tree.map(cut, tree)


def _merge(tree: PyTree, axis: int = 0) -> PyTree:
    def join(leaf):
        if leaf.ndim <= axis + 1:
            return leaf
        shape = leaf.shape
        return leaf.reshape(
            *shape[:axis], shape[axis] * shape[axis + 1], *shape[axis + 2 :]
        )

    return jax.tree.map(join, tree)


def _axes(tree: PyTree, min_ndim: int = 2) -> PyTree:
    return jax.tree.map(
        lambda axis, leaf: 1 if (axis and jnp.ndim(leaf) >= min_ndim) else 0,
        get_partition_spec(tree),
        tree,
    )


def replicated(tree: PyTree) -> PyTree:
    return jax.tree.map(
        lambda axis, leaf: None if (axis or isinstance(leaf, BufferState)) else leaf,
        get_partition_spec(tree),
        tree,
        is_leaf=lambda node: isinstance(node, BufferState),
    )


@struct.dataclass(frozen=True)
class PopulationState:
    algorithm_states: PyTree
    step: Array

    @property
    def params(self) -> PyTree:
        return self.algorithm_states.params

    @property
    def roles(self) -> dict[str, PyTree]:
        count, *_ = jax.tree.leaves(self.params)[0].shape
        return {
            f"role:{index}": jax.tree.map(lambda leaf: leaf[index], self.params)
            for index in range(count)
        }

    def partition_spec(self, spec: P) -> "PopulationState":
        return self.replace(
            algorithm_states=jax.tree.map(
                lambda leaf_spec, leaf: leaf_spec if jnp.ndim(leaf) >= 2 else P(),
                get_partition_spec(self.algorithm_states, spec),
                self.algorithm_states,
            ),
            step=P(),
        )


@dataclass
class Population(Wrapper):
    count: int

    def init(self, key: Key, timestep: Timestep) -> tuple[PopulationState, PyTree]:
        num_envs, *_ = timestep.terminated.shape
        assert num_envs % self.count == 0, (
            f"num_envs ({num_envs}) must be divisible by count ({self.count})"
        )
        keys = jax.random.split(key, self.count)
        split_timestep = _split(timestep, self.count)
        single_timestep = jax.tree.map(
            lambda leaf: leaf[:, 0] if leaf.ndim >= 2 else leaf, split_timestep
        )
        state_shape, carry_shape = jax.eval_shape(
            self.algorithm.init, keys[0], single_timestep
        )
        state_axes = _axes(state_shape, min_ndim=1)
        carry_axes = jax.tree.map(
            lambda leaf: 1 if jnp.ndim(leaf) >= 1 else 0, carry_shape
        )
        algorithm_states, carries = jax.vmap(
            self.algorithm.init,
            in_axes=(0, 1),
            out_axes=(state_axes, carry_axes),
        )(keys, split_timestep)
        state = PopulationState(
            algorithm_states=algorithm_states,
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
        )
        return state, _merge(carries)

    def synchronize(self, state: PopulationState) -> PopulationState:
        steps = jnp.broadcast_to(state.step, (self.count,))
        return state.replace(
            algorithm_states=state.algorithm_states.replace(step=steps)
        )

    def step(
        self,
        state: PopulationState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature=1.0,
    ) -> tuple[PopulationState, PyTree, Array, PyTree]:
        state = self.synchronize(state)
        keys = jax.random.split(key, self.count)
        split_timestep = _split(timestep, self.count)
        split_carry = _split(carry, self.count)
        state_axes = _axes(state.algorithm_states)
        carry_axes = jax.tree.map(
            lambda leaf: 1 if jnp.ndim(leaf) >= 2 else 0, split_carry
        )
        algorithm_states, carries, actions, auxes = jax.vmap(
            self.algorithm.step,
            in_axes=(state_axes, carry_axes, 0, 1, None),
            out_axes=(state_axes, carry_axes, 1, 1),
        )(state.algorithm_states, split_carry, keys, split_timestep, temperature)
        return (
            state.replace(algorithm_states=algorithm_states),
            _merge(carries),
            _merge(actions),
            _merge(auxes),
        )

    def update(
        self, state: PopulationState, key: Key, transitions: Transition
    ) -> PopulationState:
        state = self.synchronize(state)
        keys = jax.random.split(key, self.count)
        split_transitions = _split(transitions, self.count, axis=1)
        state_axes = _axes(state.algorithm_states)
        algorithm_states = jax.vmap(
            self.algorithm.update,
            in_axes=(state_axes, 0, 2),
            out_axes=state_axes,
        )(state.algorithm_states, keys, split_transitions)
        return state.replace(algorithm_states=algorithm_states)

    def reset(
        self,
        state: PopulationState,
        target: PyTree,
        mask: Array,
    ) -> PopulationState:
        def apply(new, old):
            if isinstance(old, BufferState):
                return replace(
                    old,
                    current_index=jnp.where(
                        mask, jnp.zeros_like(old.current_index), old.current_index
                    ),
                    is_full=jnp.where(mask, jnp.zeros_like(old.is_full), old.is_full),
                )
            if new is None:
                return old
            return jnp.where(
                mask.reshape((mask.shape[0], *(1,) * (old.ndim - 1))),
                new,
                old,
            )

        algorithm_states = jax.tree.map(
            apply,
            target,
            state.algorithm_states,
            is_leaf=lambda node: node is None or isinstance(node, BufferState),
        )
        return state.replace(algorithm_states=algorithm_states)
