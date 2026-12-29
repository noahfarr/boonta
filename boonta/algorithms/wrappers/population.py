from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree, get_partition_spec
from boonta.utils.typing import BufferState

from .wrapper import Wrapper


@struct.dataclass(frozen=True)
class PopulationState:
    algorithm_states: PyTree

    @property
    def params(self) -> PyTree:
        return self.algorithm_states.params

    @property
    def roles(self) -> dict[str, PyTree]:
        count, *_ = jax.tree.leaves(self.params)[0].shape
        return {
            f"role:{index}": jax.tree.map(
                lambda leaf, index=index: leaf[index], self.params
            )
            for index in range(count)
        }

    def partition_spec(self, spec: P) -> "PopulationState":
        return self.replace(
            algorithm_states=jax.tree.map(
                lambda leaf_spec, leaf: (
                    P(None, *leaf_spec) if jnp.ndim(leaf) > 1 else P()
                ),
                get_partition_spec(self.algorithm_states, spec),
                self.algorithm_states,
            ),
        )


@dataclass
class Population(Wrapper):
    count: int

    def init(self, key: Key, timestep: Timestep) -> tuple[PopulationState, PyTree]:
        num_envs, *_ = timestep.terminated.shape
        assert num_envs % self.count == 0, (
            f"Expected num_envs ({num_envs}) to be divisible by count ({self.count})."
        )
        timestep = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.count, *leaf.shape[1:]), timestep
        )
        algorithm_states, carry = jax.vmap(
            self.algorithm.init, in_axes=(0, 1), out_axes=(0, 1)
        )(jax.random.split(key, self.count), timestep)
        state = PopulationState(algorithm_states=algorithm_states)
        return state, jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]), carry
        )

    def step(
        self,
        state: PopulationState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature=1.0,
    ) -> tuple[PopulationState, PyTree, Array, PyTree]:
        carry, timestep = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.count, *leaf.shape[1:]),
            (carry, timestep),
        )
        algorithm_states, *outputs = jax.vmap(
            self.algorithm.step,
            in_axes=(0, 1, 0, 1, None),
            out_axes=(0, 1, 1, 1),
        )(
            state.algorithm_states,
            carry,
            jax.random.split(key, self.count),
            timestep,
            temperature,
        )
        carry, action, aux = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]), outputs
        )
        return state.replace(algorithm_states=algorithm_states), carry, action, aux

    def update(
        self, state: PopulationState, key: Key, trajectory: Trajectory
    ) -> tuple[PopulationState, PyTree]:
        timesteps, actions, aux = jax.tree.map(
            lambda leaf: leaf.reshape(leaf.shape[0], -1, self.count, *leaf.shape[2:]),
            (trajectory.timesteps, trajectory.actions, trajectory.aux),
        )
        initial_carry, carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.count, *leaf.shape[1:]),
            (trajectory.initial_carry, trajectory.carry),
        )
        trajectory = Trajectory(
            timesteps=timesteps,
            actions=actions,
            aux=aux,
            initial_carry=initial_carry,
            carry=carry,
        )
        in_axes = Trajectory(
            timesteps=2,
            actions=2,
            aux=2,
            initial_carry=1 if trajectory.initial_carry is not None else None,
            carry=1 if trajectory.carry is not None else None,
        )
        algorithm_states, update_aux = jax.vmap(
            self.algorithm.update, in_axes=(0, 0, in_axes)
        )(state.algorithm_states, jax.random.split(key, self.count), trajectory)
        return state.replace(algorithm_states=algorithm_states), update_aux

    def unwrap(self, state: PopulationState) -> dict[str, tuple[object, PyTree]]:
        return {
            f"member:{index}": (
                self.algorithm,
                jax.tree.map(
                    lambda leaf, index=index: leaf[index], state.algorithm_states
                ),
            )
            for index in range(self.count)
        }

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
