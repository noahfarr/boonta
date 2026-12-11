import math
from dataclasses import dataclass, field
from functools import partial

import flax.linen as nn
import jax
import lox
from boonta.algorithms import Algorithm
from boonta.datasets import Dataset, DatasetState
from flax import struct
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes
from boonta.utils import Key, PyTree, Timestep, get_partition_spec
from boonta.utils.typing import Environment, EnvState

from .podracer import Lap, Pit


@struct.dataclass(frozen=True)
class QuadinarosConfig:
    batch_shape: tuple[int, ...]


@struct.dataclass(frozen=True)
class QuadinarosState:
    timestep: Timestep = struct.field(metadata={"partition_spec": P("data")})
    environment_state: EnvState = struct.field(metadata={"partition_spec": P("data")})
    dataset_state: DatasetState = struct.field(metadata={"partition_spec": P("data")})
    carry: PyTree = struct.field(metadata={"partition_spec": P("data")})
    algorithm_state: PyTree
    pit_state: PyTree = None
    lap_state: PyTree = None


@dataclass(eq=False)
class Quadinaros:
    config: QuadinarosConfig
    algorithm: Algorithm
    environment: Environment
    dataset: Dataset
    pit: Pit = field(default_factory=Pit)
    lap: Lap = field(default_factory=Lap)

    def __post_init__(self):
        self.config = self.config.replace(batch_shape=tuple(self.config.batch_shape))

    def init(self, key: Key) -> QuadinarosState:
        def init_fn(key: Key, dataset_state: DatasetState) -> QuadinarosState:
            environment_key, algorithm_key, pit_key, lap_key = jax.random.split(key, 4)
            pit_key, call_key = jax.random.split(pit_key)
            lap_key, step_key = jax.random.split(lap_key)
            environment_state, timestep = self.environment.init(environment_key)
            algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
            state = QuadinarosState(
                timestep=timestep,
                environment_state=environment_state,
                dataset_state=dataset_state,
                carry=carry,
                algorithm_state=algorithm_state,
            )
            state = state.replace(
                pit_state=self.pit.init(pit_key, state),
                lap_state=self.lap.init(lap_key, state),
            )
            return self.pit(call_key, self.lap(step_key, state))

        dataset_state = jax.device_get(self.dataset.init())
        shapes = jax.eval_shape(auto_axes(init_fn, out_sharding=P()), key, dataset_state)
        partition_spec = get_partition_spec(shapes)
        return jax.jit(
            auto_axes(lambda *args: nn.unbox(init_fn(*args)), out_sharding=partition_spec),
            in_shardings=(P(), partition_spec.dataset_state),
        )(key, dataset_state)

    def rollout(self, state: QuadinarosState, key, temperature):
        algorithm_key, environment_key, lap_key = jax.random.split(key, 3)

        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, state.carry, algorithm_key, state.timestep, temperature
        )
        environment_state, timestep = self.environment.step(
            environment_key, state.environment_state, action
        )

        algorithm_state = algorithm_state.replace(
            step=algorithm_state.step
            + self.environment.num_envs * self.environment.num_agents
        )
        state = self.lap(
            lap_key,
            state.replace(
                algorithm_state=algorithm_state,
                carry=carry,
                timestep=timestep,
                environment_state=environment_state,
            ),
        )
        return state, None

    @property
    def batch_size(self) -> int:
        return math.prod(self.config.batch_shape)

    @partial(jax.jit, static_argnums=(0, 3), donate_argnames="state")
    @lox.spool
    @partial(lox.strip, tags=["evaluation"])
    def fit(self, state: QuadinarosState, key: Key, num_updates: int) -> PyTree:
        def step(state: QuadinarosState, key: Key) -> QuadinarosState:
            update_key, sample_key, pit_key, call_key = jax.random.split(key, 4)
            dataset_state, batch = self.dataset.sample(
                state.dataset_state, sample_key, self.config.batch_shape
            )
            batch = jax.lax.with_sharding_constraint(batch, P("data"))
            algorithm_state = self.algorithm.update(
                state.algorithm_state, update_key, batch
            )
            algorithm_state = algorithm_state.replace(
                step=algorithm_state.step + self.batch_size
            )
            pit_state = self.pit.update(state.pit_state, pit_key, batch, algorithm_state)
            state = state.replace(
                algorithm_state=algorithm_state, dataset_state=dataset_state, pit_state=pit_state
            )
            return self.pit(call_key, state)

        partition_spec = jax.tree.map(lambda leaf: jax.typeof(leaf).sharding.spec, state)
        keys = jax.random.split(key, num_updates)
        state, _ = jax.lax.scan(
            lambda state, key: (auto_axes(step, out_sharding=partition_spec)(state, key), None),
            state,
            keys,
        )
        return state

    def train(self, state: QuadinarosState, key: Key, num_updates: int) -> PyTree:
        sharding = jax.tree.map(lambda leaf: leaf.sharding, state.dataset_state)
        dataset_state = self.dataset.update(
            state.dataset_state, jax.random.fold_in(key, 1), sharding
        )
        return self.fit(state.replace(dataset_state=dataset_state), key, num_updates)

    @partial(jax.jit, static_argnums=(0, 3))
    @lox.spool
    @partial(lox.strip, tags=["training"])
    def evaluate(self, state: QuadinarosState, key: Key, num_steps: int) -> PyTree:
        def evaluate_fn(state: QuadinarosState, key: Key) -> QuadinarosState:
            reset_key, rollout_key, lap_key, call_key = jax.random.split(key, 4)
            rollout_keys = jax.random.split(rollout_key, num_steps)
            environment_state, timestep = self.environment.init(reset_key)
            _, carry = self.algorithm.init(reset_key, timestep)
            state = self.pit(
                call_key,
                self.lap(
                    lap_key,
                    state.replace(
                        timestep=timestep,
                        environment_state=environment_state,
                        carry=carry,
                    ),
                ),
            )
            state, _ = jax.lax.scan(
                partial(self.rollout, temperature=0.0), state, rollout_keys
            )
            self.environment.close(state.environment_state)
            return state

        partition_spec = jax.tree.map(lambda leaf: jax.typeof(leaf).sharding.spec, state)
        return auto_axes(evaluate_fn, out_sharding=partition_spec)(state, key)

    def close(self, state: QuadinarosState) -> QuadinarosState:
        self.environment.close(state.environment_state)
        self.dataset.close()
        return state

