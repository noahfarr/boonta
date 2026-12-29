from dataclasses import dataclass, field
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes

from boonta import Timestep, Trajectory
from boonta.algorithms import Algorithm
from boonta.utils import Array, Key, PyTree, canonicalize_dtype, get_partition_spec
from boonta.utils.typing import Environment, EnvState

from .podracer import Pit


@struct.dataclass(frozen=True)
class AnakinState:
    timestep: Timestep = struct.field(metadata={"partition_spec": P("data")})
    environment_state: EnvState = struct.field(metadata={"partition_spec": P("data")})
    carry: PyTree = struct.field(metadata={"partition_spec": P("data")})
    algorithm_state: PyTree
    step: Array = struct.field(metadata={"partition_spec": P()})
    pit_state: PyTree = None


@dataclass(eq=False)
class Anakin:
    algorithm: Algorithm
    environment: Environment
    rollout_length: int
    pit: Pit = field(default_factory=Pit)

    def rollout(self, state: AnakinState, key, temperature):
        algorithm_key, environment_key = jax.random.split(key)

        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state,
            state.carry,
            algorithm_key,
            state.timestep,
            temperature,
        )
        environment_state, timestep = self.environment.step(
            environment_key, state.environment_state, action
        )

        step = (state.timestep, action, aux)

        state = state.replace(
            algorithm_state=algorithm_state,
            carry=carry,
            timestep=timestep,
            environment_state=environment_state,
            step=state.step + self.environment.num_envs * self.environment.num_agents,
        )
        return state, step

    @partial(jax.jit, static_argnums=0)
    def init(self, key: Key) -> AnakinState:
        def init_fn(key: Key) -> AnakinState:
            environment_key, algorithm_key, pit_key = jax.random.split(key, 3)
            pit_key, call_key = jax.random.split(pit_key)
            environment_state, timestep = self.environment.init(environment_key)
            algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
            state = AnakinState(
                timestep=timestep,
                environment_state=environment_state,
                carry=carry,
                algorithm_state=algorithm_state,
                step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            )
            state = state.replace(pit_state=self.pit.init(pit_key, state))
            return self.pit(call_key, state)

        shapes = jax.eval_shape(auto_axes(init_fn, out_sharding=P()), key)
        partition_spec = get_partition_spec(shapes)
        return auto_axes(
            lambda key: nn.unbox(init_fn(key)), out_sharding=partition_spec
        )(key)

    @property
    def batch_size(self) -> int:
        return (
            self.environment.num_envs
            * self.rollout_length
            * self.environment.num_agents
        )

    @partial(jax.jit, static_argnums=(0, 3), donate_argnames="state")
    @partial(lox.spool, unify=True)
    @partial(lox.strip, tags=["evaluation"])
    def train(self, state: AnakinState, key: Key, num_steps: int) -> AnakinState:
        num_updates = num_steps // self.batch_size
        if num_updates < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one update "
                f"({self.batch_size} steps)."
            )

        def update(state: AnakinState, key):
            rollout_key, update_key, pit_key, call_key = jax.random.split(key, 4)

            rollout_keys = jax.random.split(rollout_key, self.rollout_length)
            initial_carry = state.carry
            timesteps = jax.tree.map(
                lambda leaf: (
                    jnp.empty((self.rollout_length + 1, *leaf.shape), leaf.dtype)
                    .at[0]
                    .set(leaf)
                ),
                state.timestep,
            )

            def step(carry, inputs):
                state, timesteps = carry
                index, key = inputs
                state, (_, action, aux) = self.rollout(state, key, temperature=1.0)
                timesteps = jax.tree.map(
                    lambda leaves, leaf: leaves.at[index].set(leaf),
                    timesteps,
                    state.timestep,
                )
                return (state, timesteps), (action, aux)

            (state, timesteps), (actions, aux) = jax.lax.scan(
                step,
                (state, timesteps),
                (jnp.arange(1, self.rollout_length + 1), rollout_keys),
            )
            trajectory = Trajectory(
                timesteps=timesteps,
                actions=actions,
                aux=aux,
                initial_carry=initial_carry,
                carry=state.carry,
            )
            algorithm_state, aux = self.algorithm.update(
                state.algorithm_state, update_key, trajectory
            )
            pit_state = self.pit.update(
                state.pit_state, pit_key, trajectory, algorithm_state, aux
            )
            state = state.replace(algorithm_state=algorithm_state, pit_state=pit_state)
            return self.pit(call_key, state)

        partition_spec = jax.tree.map(
            lambda leaf: jax.typeof(leaf).sharding.spec, state
        )
        keys = jax.random.split(key, num_updates)
        state, _ = jax.lax.scan(
            lambda state, key: (
                auto_axes(update, out_sharding=partition_spec)(state, key),
                None,
            ),
            state,
            keys,
        )
        return state

    @partial(jax.jit, static_argnums=(0, 3))
    @lox.spool
    @partial(lox.strip, tags=["training"])
    def evaluate(self, state: AnakinState, key: Key, num_steps: int) -> PyTree:
        rollout_length = num_steps // (
            self.environment.num_envs * self.environment.num_agents
        )
        if rollout_length < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one step of "
                f"every environment ({self.environment.num_envs} environments × "
                f"{self.environment.num_agents} agents)."
            )

        def evaluate_fn(state: AnakinState, key: Key) -> AnakinState:
            reset_key, rollout_key, call_key = jax.random.split(key, 3)
            rollout_keys = jax.random.split(rollout_key, rollout_length)
            environment_state, timestep = self.environment.init(reset_key)
            _, carry = self.algorithm.init(reset_key, timestep)
            state = self.pit(
                call_key,
                state.replace(
                    timestep=timestep,
                    environment_state=environment_state,
                    carry=carry,
                ),
            )
            state, _ = jax.lax.scan(
                partial(self.rollout, temperature=0.0), state, rollout_keys
            )
            self.environment.close(state.environment_state)
            return state

        partition_spec = jax.tree.map(
            lambda leaf: jax.typeof(leaf).sharding.spec, state
        )
        return auto_axes(evaluate_fn, out_sharding=partition_spec)(state, key)

    @partial(jax.jit, static_argnums=0)
    def close(self, state: AnakinState) -> AnakinState:
        self.environment.close(state.environment_state)
        return state
