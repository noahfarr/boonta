import itertools
import queue
import threading
from dataclasses import dataclass, field
from functools import cached_property, partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import (
    AxisType,
    Mesh,
    NamedSharding,
    auto_axes,
    make_single_device_sharding,
)
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.algorithms import Algorithm
from boonta.algorithms.wrappers.population import Population
from boonta.algorithms.wrappers.wrapper import Wrapper
from boonta.utils import (
    Array,
    Key,
    PyTree,
    canonicalize_dtype,
    concatenate,
    get_partition_spec,
    take,
)
from boonta.utils.typing import Environment, EnvState

from .podracer import Pit


@struct.dataclass(frozen=True)
class ActorState:
    timestep: Timestep
    environment_state: EnvState
    carry: PyTree = None
    algorithm_state: PyTree = None
    step: Array = None
    pit_state: PyTree = None


@struct.dataclass(frozen=True)
class SebulbaState:
    actors: tuple
    algorithm_state: PyTree
    step: Array
    pit_state: PyTree = None
    version: int = struct.field(pytree_node=False, default=0)


@dataclass(eq=False)
class Sebulba:
    algorithm: Algorithm
    environment: Environment
    rollout_length: int
    pit: Pit = field(default_factory=Pit)
    policy_lag: int = 1

    def __post_init__(self):
        self.threads, self.parameters, self.rollouts = [], [], []
        self.version = 0
        if self.policy_lag < 0:
            raise ValueError(
                f"Expected policy_lag ({self.policy_lag}) to be at least 0."
            )
        assert not (
            isinstance(self.algorithm, Population)
            or (
                isinstance(self.algorithm, Wrapper) and self.algorithm.wraps(Population)
            )
        ), (
            f"{type(self.algorithm).__name__} runs a population, which sebulba does not support: "
            f"their step counts never reach the learner, and the league would credit each rollout to "
            f"the opponent drawn one update after the one that played it. Use anakin."
        )

    @cached_property
    def actor_mesh(self) -> Mesh:
        learner_mesh = jax.sharding.get_mesh()
        assert not learner_mesh.empty, (
            "Sebulba places its actors around the run's mesh, so set the mesh first."
        )
        learner_devices = set(learner_mesh.devices.flat)
        devices = [
            device for device in jax.devices() if device not in learner_devices
        ] or list(learner_devices)
        return jax.make_mesh(
            (len(devices), 1),
            ("data", "model"),
            axis_types=(AxisType.Explicit,) * 2,
            devices=devices,
        )

    def rollout(self, state: ActorState, key, temperature):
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
    @lox.spool
    @partial(lox.strip, tags=["evaluation"])
    def unroll(self, state: ActorState, key: Key):
        call_key, rollout_key = jax.random.split(key)
        state = self.pit(call_key, state)
        keys = jax.random.split(rollout_key, self.rollout_length)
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
            (jnp.arange(1, self.rollout_length + 1), keys),
        )
        trajectory = Trajectory(
            timesteps=timesteps,
            actions=actions,
            aux=aux,
            initial_carry=initial_carry,
            carry=state.carry,
        )
        return state, trajectory

    def join_actors(self) -> None:
        for parameters in self.parameters:
            while not parameters.empty():
                parameters.get()
            parameters.put(None)
        for thread in self.threads:
            thread.join()
        self.threads, self.parameters, self.rollouts = [], [], []

    @partial(jax.jit, static_argnums=0)
    @partial(lox.spool, unify=True)
    def update(
        self,
        algorithm_state: PyTree,
        pit_state: PyTree,
        key: Key,
        trajectory: Trajectory,
    ):
        def update_fn(algorithm_state, pit_state, key, trajectory):
            algorithm_key, pit_key = jax.random.split(key)
            algorithm_state, aux = self.algorithm.update(
                algorithm_state, algorithm_key, trajectory
            )
            pit_state = self.pit.update(
                pit_state, pit_key, trajectory, algorithm_state, aux
            )
            return algorithm_state, pit_state

        partition_spec = jax.tree.map(
            lambda leaf: jax.typeof(leaf).sharding.spec, (algorithm_state, pit_state)
        )
        return auto_axes(update_fn, out_sharding=partition_spec)(
            algorithm_state, pit_state, key, trajectory
        )

    def init(self, key: Key) -> SebulbaState:
        def init_fn(algorithm_key, pit_key, timestep):
            algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
            step = jnp.array(0, dtype=canonicalize_dtype(jnp.int64))
            pit_state = self.pit.init(
                pit_key, ActorState(timestep, None, carry, algorithm_state, step)
            )
            return algorithm_state, carry, pit_state, step

        learner = jax.sharding.get_mesh()
        assert self.environment.num_envs % learner.shape["data"] == 0, (
            f"Expected num_envs ({self.environment.num_envs}) to be divisible by the "
            f"number of learner devices ({learner.shape['data']})."
        )
        environment_key, algorithm_key, pit_key, hook_key = jax.random.split(key, 4)
        devices = list(self.actor_mesh.devices.flat)

        with jax.set_mesh(None):
            environments = [
                jax.jit(self.environment.init)(
                    jax.device_put(
                        jax.random.fold_in(environment_key, index),
                        make_single_device_sharding(device),
                    )
                )
                for index, device in enumerate(devices)
            ]

        timestep = concatenate(
            [
                jax.device_put(actor_timestep, NamedSharding(learner, P()))
                for _, actor_timestep in environments
            ]
        )
        shapes = jax.eval_shape(
            auto_axes(init_fn, out_sharding=P()), algorithm_key, pit_key, timestep
        )
        partition_spec = get_partition_spec(shapes)
        algorithm_state, carry, pit_state, step = jax.jit(
            auto_axes(
                lambda *args: nn.unbox(init_fn(*args)), out_sharding=partition_spec
            )
        )(algorithm_key, pit_key, timestep)
        initial_step = jax.device_get(step)

        actors, num_steps = [], 0
        with jax.set_mesh(None):
            for index, (device, (environment_state, actor_timestep)) in enumerate(
                zip(devices, environments)
            ):
                actor_state = ActorState(
                    timestep=actor_timestep,
                    environment_state=environment_state,
                    carry=take(carry, index, len(devices)),
                    algorithm_state=jax.tree.map(
                        lambda leaf, spec: None if "data" in spec else leaf,
                        algorithm_state,
                        get_partition_spec(algorithm_state),
                    ),
                    step=step,
                    pit_state=pit_state,
                )
                actor_state = jax.jit(self.pit)(
                    *jax.device_put(
                        (jax.random.fold_in(hook_key, index), actor_state),
                        make_single_device_sharding(device),
                    )
                )
                num_steps += jax.device_get(actor_state.step) - initial_step
                actors.append(
                    actor_state.replace(algorithm_state=None, pit_state=None, step=None)
                )
        step = step + num_steps
        return SebulbaState(
            actors=tuple(actors),
            algorithm_state=algorithm_state,
            step=step,
            pit_state=pit_state,
        )

    @property
    def batch_size(self) -> int:
        return (
            self.actor_mesh.size
            * self.environment.num_envs
            * self.rollout_length
            * self.environment.num_agents
        )

    def train(self, state: SebulbaState, key: Key, num_steps: int) -> PyTree:
        num_updates = num_steps // self.batch_size
        if num_updates < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one update "
                f"({self.batch_size} steps)."
            )
        mesh = jax.sharding.get_mesh()
        actor_key, learner_key = jax.random.split(key)

        def actor_fn(index, device, actor_state, parameters, rollouts):
            try:
                key = jax.random.fold_in(
                    jax.device_put(actor_key, make_single_device_sharding(device)),
                    index,
                )
                for rollout in itertools.count():
                    message = parameters.get()
                    if message is None:
                        return
                    version, (algorithm_state, pit_state, step) = message
                    actor_state = jax.device_put(
                        actor_state.replace(
                            algorithm_state=jax.tree.map(
                                lambda leaf, spec: None if "data" in spec else leaf,
                                algorithm_state,
                                get_partition_spec(algorithm_state),
                            ),
                            pit_state=pit_state,
                            step=step,
                        ),
                        make_single_device_sharding(device),
                    )
                    initial_step = actor_state.step
                    (actor_state, trajectory), log = self.unroll(
                        actor_state, jax.random.fold_in(key, rollout)
                    )
                    log, rollout_steps = jax.device_put(
                        (log, actor_state.step - initial_step),
                        NamedSharding(mesh, P()),
                    )
                    rollouts.put(
                        (
                            version,
                            actor_state.replace(
                                algorithm_state=None, pit_state=None, step=None
                            ),
                            trajectory,
                            log,
                            rollout_steps,
                        )
                    )
            except BaseException as error:
                rollouts.put(error)

        if not self.threads or state.version != self.version:
            self.join_actors()
            devices = list(self.actor_mesh.devices.flat)
            self.parameters = [queue.Queue() for _ in devices]
            self.rollouts = [queue.Queue() for _ in devices]
            for parameters in self.parameters:
                for _ in range(self.policy_lag + 1):
                    parameters.put(
                        (
                            self.version,
                            (state.algorithm_state, state.pit_state, state.step),
                        )
                    )
            self.threads = [
                threading.Thread(
                    target=actor_fn, args=actor, name=f"actor-{index}", daemon=True
                )
                for index, actor in enumerate(
                    zip(
                        range(len(devices)),
                        devices,
                        state.actors,
                        self.parameters,
                        self.rollouts,
                    )
                )
            ]
            for thread in self.threads:
                thread.start()

        algorithm_state, pit_state, step = (
            state.algorithm_state,
            state.pit_state,
            state.step,
        )
        logs = []
        try:
            for update in range(num_updates):
                batch = [rollouts.get() for rollouts in self.rollouts]
                for item in batch:
                    if isinstance(item, BaseException):
                        raise item
                versions, actors, trajectories, actor_logs, rollout_steps = zip(*batch)
                timesteps, actions, aux = concatenate(
                    [
                        jax.device_put(
                            (t.timesteps, t.actions, t.aux),
                            NamedSharding(mesh, P(None, "data")),
                        )
                        for t in trajectories
                    ],
                    axis=1,
                )
                initial_carry, carry = concatenate(
                    [
                        jax.device_put(
                            (t.initial_carry, t.carry), NamedSharding(mesh, P("data"))
                        )
                        for t in trajectories
                    ]
                )
                trajectory = Trajectory(timesteps, actions, aux, initial_carry, carry)
                step = sum(rollout_steps, step)
                update_key = jax.device_put(
                    jax.random.fold_in(learner_key, update), NamedSharding(mesh, P())
                )
                (algorithm_state, pit_state), update_log = self.update(
                    algorithm_state, pit_state, update_key, trajectory
                )
                lag = jnp.asarray(
                    [self.version - sum(versions) / len(versions)], jnp.float32
                )
                self.version += 1
                for parameters in self.parameters:
                    parameters.put((self.version, (algorithm_state, pit_state, step)))
                logs.append(
                    concatenate(actor_logs)
                    | update_log
                    | lox.logdict({"sebulba/policy_lag": lag})
                )
        except BaseException:
            self.join_actors()
            raise
        state = SebulbaState(
            actors=tuple(actors),
            algorithm_state=algorithm_state,
            step=step,
            pit_state=pit_state,
            version=self.version,
        )
        return state, concatenate(logs)

    @partial(jax.jit, static_argnums=(0, 3))
    @lox.spool
    @partial(lox.strip, tags=["training"])
    def evaluate(self, state: SebulbaState, key: Key, num_steps: int) -> PyTree:
        rollout_length = num_steps // (
            self.environment.num_envs * self.environment.num_agents
        )
        if rollout_length < 1:
            raise ValueError(
                f"Expected num_steps ({num_steps}) to cover at least one step of "
                f"every environment ({self.environment.num_envs} environments × "
                f"{self.environment.num_agents} agents)."
            )

        def evaluate_fn(state: SebulbaState, key: Key) -> ActorState:
            reset_key, rollout_key, call_key = jax.random.split(key, 3)
            environment_state, timestep = self.environment.init(reset_key)
            _, carry = self.algorithm.init(reset_key, timestep)
            actor_state = self.pit(
                call_key,
                ActorState(
                    timestep=timestep,
                    environment_state=environment_state,
                    carry=carry,
                    algorithm_state=jax.tree.map(
                        lambda leaf, spec: None if "data" in spec else leaf,
                        state.algorithm_state,
                        get_partition_spec(state.algorithm_state),
                    ),
                    step=state.step,
                    pit_state=state.pit_state,
                ),
            )
            rollout_keys = jax.random.split(rollout_key, rollout_length)
            actor_state, _ = jax.lax.scan(
                partial(self.rollout, temperature=0.0), actor_state, rollout_keys
            )
            self.environment.close(actor_state.environment_state)
            return actor_state

        specs = jax.tree.map(lambda leaf: jax.typeof(leaf).sharding.spec, state)
        actor, *_ = state.actors
        partition_spec = get_partition_spec(actor, P("data")).replace(
            algorithm_state=jax.tree.map(
                lambda spec: None if "data" in spec else spec,
                specs.algorithm_state,
                is_leaf=lambda node: isinstance(node, P),
            ),
            step=specs.step,
            pit_state=specs.pit_state,
        )
        return auto_axes(evaluate_fn, out_sharding=partition_spec)(state, key)

    def close(self, state) -> PyTree:
        self.join_actors()
        with jax.set_mesh(None):
            for actor_state in getattr(state, "actors", (state,)):
                self.environment.close(actor_state.environment_state)
        return state
