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
from boonta.datasets import Dataset
from boonta.utils import Array, Key, PyTree, canonicalize_dtype, get_partition_spec
from boonta.utils.typing import Environment, EnvState

from .podracer import Pit


@struct.dataclass(frozen=True)
class QuadinarosState:
    timestep: Timestep = struct.field(metadata={"partition_spec": P("data")})
    environment_state: EnvState = struct.field(metadata={"partition_spec": P("data")})
    buffer: Trajectory = struct.field(metadata={"partition_spec": P(None, "data")})
    carry: PyTree = struct.field(metadata={"partition_spec": P("data")})
    algorithm_state: PyTree
    step: Array = struct.field(metadata={"partition_spec": P()})
    pit_state: PyTree = None


@dataclass(eq=False)
class Quadinaros:
    algorithm: Algorithm
    environment: Environment
    dataset: Dataset
    num_samples: int
    num_updates: int = 1
    buffer_size: int | None = None
    pit: Pit = field(default_factory=Pit)

    def __post_init__(self):
        if self.buffer_size is None and self.dataset.size is None:
            raise ValueError(
                "The dataset has no end, so set buffer_size to how many samples "
                "to hold at a time."
            )

    def init(self, key: Key) -> QuadinarosState:
        def init_fn(key: Key, buffer: Trajectory) -> QuadinarosState:
            environment_key, algorithm_key, pit_key = jax.random.split(key, 3)
            pit_key, call_key = jax.random.split(pit_key)
            environment_state, timestep = self.environment.init(environment_key)
            algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
            state = QuadinarosState(
                timestep=timestep,
                environment_state=environment_state,
                buffer=buffer,
                carry=carry,
                algorithm_state=algorithm_state,
                step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            )
            state = state.replace(pit_state=self.pit.init(pit_key, state))
            return self.pit(call_key, state)

        buffer_key, key = jax.random.split(key)
        num_shards = jax.sharding.get_abstract_mesh().shape["data"]
        num_rows = min(
            n for n in (self.buffer_size, self.dataset.size) if n is not None
        )
        buffer = jax.device_put(
            self.dataset.sample(buffer_key, num_rows // num_shards * num_shards),
            P(None, "data"),
        )
        shapes = jax.eval_shape(auto_axes(init_fn, out_sharding=P()), key, buffer)
        partition_spec = get_partition_spec(shapes)
        return jax.jit(
            auto_axes(
                lambda *args: nn.unbox(init_fn(*args)), out_sharding=partition_spec
            ),
            in_shardings=(P(), partition_spec.buffer),
        )(key, buffer)

    def rollout(self, state: QuadinarosState, key, temperature):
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

    @property
    def batch_size(self) -> int:
        return self.num_updates * self.num_samples * self.dataset.length

    @partial(jax.jit, static_argnums=(0, 3), donate_argnames="state")
    @partial(lox.spool, unify=True)
    @partial(lox.strip, tags=["evaluation"])
    def update(self, state: QuadinarosState, key: Key, num_steps: int) -> PyTree:
        num_batches = num_steps // self.batch_size
        if num_batches < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one update "
                f"({self.batch_size} steps)."
            )

        num_shards = jax.sharding.get_abstract_mesh().shape["data"]
        if self.num_samples % num_shards:
            raise ValueError(
                f"Expected num_samples ({self.num_samples}) to split evenly over "
                f"the {num_shards} devices of the data axis."
            )

        def sample(buffer: Trajectory, key: Key) -> Trajectory:
            leaf, *_ = jax.tree.leaves(buffer.actions)
            _, rows, *_ = leaf.shape
            index = jax.random.randint(
                jax.random.fold_in(key, jax.lax.axis_index("data")),
                (self.num_samples // num_shards,),
                0,
                rows,
            )
            return jax.tree.map(lambda leaf: leaf[:, index], buffer)

        def step(state: QuadinarosState, key: Key) -> QuadinarosState:
            update_key, sample_key, pit_key, call_key = jax.random.split(key, 4)
            trajectory = jax.shard_map(
                sample, in_specs=(P(None, "data"), P()), out_specs=P(None, "data")
            )(state.buffer, sample_key)
            algorithm_state, aux = self.algorithm.update(
                state.algorithm_state, update_key, trajectory
            )
            pit_state = self.pit.update(
                state.pit_state, pit_key, trajectory, algorithm_state, aux
            )
            state = state.replace(
                algorithm_state=algorithm_state,
                step=state.step + self.num_samples * self.dataset.length,
                pit_state=pit_state,
            )
            return self.pit(call_key, state)

        partition_spec = jax.tree.map(
            lambda leaf: jax.typeof(leaf).sharding.spec, state
        )
        keys = jax.random.split(key, num_batches * self.num_updates)
        state, _ = jax.lax.scan(
            lambda state, key: (
                auto_axes(step, out_sharding=partition_spec)(state, key),
                None,
            ),
            state,
            keys,
        )
        return state

    def train(self, state: QuadinarosState, key: Key, num_steps: int) -> PyTree:
        size = self.dataset.size
        if self.buffer_size is not None and (size is None or self.buffer_size < size):
            buffer_steps = self.buffer_size * self.dataset.length
            step = int(state.step)
            next_step = step + num_steps // self.batch_size * self.batch_size
            if next_step // buffer_steps > step // buffer_steps:
                leaf, *_ = jax.tree.leaves(state.buffer.actions)
                _, num_rows, *_ = leaf.shape
                buffer = self.dataset.sample(jax.random.fold_in(key, 1), num_rows)
                state = state.replace(buffer=jax.device_put(buffer, P(None, "data")))
        return self.update(state, key, num_steps)

    @partial(jax.jit, static_argnums=(0, 3))
    @lox.spool
    @partial(lox.strip, tags=["training"])
    def evaluate(self, state: QuadinarosState, key: Key, num_steps: int) -> PyTree:
        rollout_length = num_steps // (
            self.environment.num_envs * self.environment.num_agents
        )
        if rollout_length < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one step of "
                f"every environment ({self.environment.num_envs} environments × "
                f"{self.environment.num_agents} agents)."
            )

        def evaluate_fn(state: QuadinarosState, key: Key) -> QuadinarosState:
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

    def close(self, state: QuadinarosState) -> QuadinarosState:
        self.environment.close(state.environment_state)
        self.dataset.close()
        return state
