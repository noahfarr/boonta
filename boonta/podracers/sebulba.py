import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property, partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import AxisType, Mesh, NamedSharding, SingleDeviceSharding, auto_axes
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

from .podracer import Lap, Pit


@struct.dataclass(frozen=True)
class ActorState:
    timestep: Timestep
    environment_state: EnvState
    carry: PyTree = None
    lap_state: PyTree = None

    def board(self, algorithm_state, pit_state=None, step=None) -> "RolloutState":
        return RolloutState(
            timestep=self.timestep,
            environment_state=self.environment_state,
            carry=self.carry,
            algorithm_state=algorithm_state,
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64))
            if step is None
            else step,
            pit_state=pit_state,
            lap_state=self.lap_state,
        )

    @classmethod
    def alight(cls, state: "RolloutState") -> "ActorState":
        return cls(
            timestep=state.timestep,
            environment_state=state.environment_state,
            carry=state.carry,
            lap_state=state.lap_state,
        )


@struct.dataclass(frozen=True)
class RolloutState:
    timestep: Timestep
    environment_state: EnvState
    carry: PyTree
    algorithm_state: PyTree
    step: Array
    pit_state: PyTree = None
    lap_state: PyTree = None


@struct.dataclass(frozen=True)
class SebulbaState:
    actors: tuple
    algorithm_state: PyTree
    step: Array
    pit_state: PyTree = None


@dataclass(eq=False)
class Sebulba:
    algorithm: Algorithm
    environment: Environment
    rollout_length: int
    pit: Pit = field(default_factory=Pit)
    lap: Lap = field(default_factory=Lap)

    def __post_init__(self):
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
            "sebulba places its actors around the run's mesh, so set it first"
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

    def rollout(self, state: RolloutState, key, temperature):
        algorithm_key, environment_key, lap_key = jax.random.split(key, 3)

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

        state = self.lap(
            lap_key,
            state.replace(
                algorithm_state=algorithm_state,
                carry=carry,
                timestep=timestep,
                environment_state=environment_state,
                step=state.step
                + self.environment.num_envs * self.environment.num_agents,
            ),
        )
        return state, step

    @partial(jax.jit, static_argnums=0)
    @lox.spool
    @partial(lox.strip, tags=["evaluation"])
    def unroll(self, state: RolloutState, key: Key):
        call_key, rollout_key = jax.random.split(key)
        state = self.pit(call_key, state)
        keys = jax.random.split(rollout_key, self.rollout_length)
        initial_carry = state.carry
        state, (timesteps, actions, aux) = jax.lax.scan(
            partial(self.rollout, temperature=1.0), state, keys
        )
        trajectory = Trajectory(
            timesteps=jax.tree.map(
                lambda steps, last: jnp.concatenate([steps, last[None]]),
                timesteps,
                state.timestep,
            ),
            actions=actions,
            aux=aux,
            initial_carry=initial_carry,
            carry=state.carry,
        )
        return state, trajectory

    @partial(jax.jit, static_argnums=0)
    @lox.spool
    def update(
        self,
        algorithm_state: PyTree,
        pit_state: PyTree,
        key: Key,
        trajectory: Trajectory,
    ):
        def update_fn(algorithm_state, pit_state, key, trajectory):
            algorithm_key, pit_key = jax.random.split(key)
            algorithm_state = self.algorithm.update(
                algorithm_state, algorithm_key, trajectory
            )
            pit_state = self.pit.update(pit_state, pit_key, trajectory, algorithm_state)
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
                pit_key, RolloutState(timestep, None, carry, algorithm_state, step)
            )
            return algorithm_state, carry, pit_state, step

        def begin(key, state):
            lap_key, step_key, call_key = jax.random.split(key, 3)
            state = state.replace(lap_state=self.lap.init(lap_key, state))
            return self.pit(call_key, self.lap(step_key, state))

        learner = jax.sharding.get_mesh()
        assert self.environment.num_envs % learner.shape["data"] == 0, (
            f"num_envs ({self.environment.num_envs}) must be divisible by the number of "
            f"learner devices ({learner.shape['data']})"
        )
        replicated = NamedSharding(learner, P())
        environment_key, algorithm_key, pit_key, hook_key = jax.random.split(key, 4)
        devices = list(self.actor_mesh.devices.flat)
        num_devices = len(devices)
        environment_keys = [
            jax.random.fold_in(environment_key, index) for index in range(num_devices)
        ]
        hook_keys = [
            jax.random.fold_in(hook_key, index) for index in range(num_devices)
        ]

        with jax.set_mesh(None):
            environments = [
                jax.jit(self.environment.init)(
                    jax.device_put(environment_key, SingleDeviceSharding(device))
                )
                for environment_key, device in zip(environment_keys, devices)
            ]

        timestep = concatenate(
            [
                jax.device_put(actor_timestep, replicated)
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
        start = jax.device_get(step)
        carries = [take(carry, index, num_devices) for index in range(num_devices)]

        actors, num_laps = [], 0
        with jax.set_mesh(None):
            for (environment_state, actor_timestep), carry, hook_key, device in zip(
                environments, carries, hook_keys, devices
            ):
                actor_state = ActorState(
                    timestep=actor_timestep,
                    environment_state=environment_state,
                    carry=carry,
                )
                rollout_state = jax.jit(begin)(
                    *jax.device_put(
                        (hook_key, actor_state.board(algorithm_state, pit_state, step)),
                        SingleDeviceSharding(device),
                    )
                )
                num_laps += jax.device_get(rollout_state.step) - start
                actors.append(ActorState.alight(rollout_state))
        step = step + num_laps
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
                f"num_steps ({num_steps}) is less than one update "
                f"({self.batch_size} steps)"
            )
        replicated = NamedSharding(jax.sharding.get_mesh(), P())
        sharded = NamedSharding(jax.sharding.get_mesh(), P(None, "data"))
        carry_sharded = NamedSharding(jax.sharding.get_mesh(), P("data"))
        devices = list(self.actor_mesh.devices.flat)
        num_devices = len(devices)
        actor_key, learner_key = jax.random.split(key)

        parameter_queues = [queue.Queue() for _ in devices]
        rollout_queues = [queue.Queue() for _ in devices]
        for parameter_queue in parameter_queues:
            parameter_queue.put((state.algorithm_state, state.pit_state, state.step))

        def drive(index, device, actor_state, parameter_queue, rollout_queue):
            try:
                key = jax.random.fold_in(
                    jax.device_put(actor_key, SingleDeviceSharding(device)), index
                )
                for rollout in range(num_updates):
                    if rollout != 1:
                        delivery = parameter_queue.get()
                        if delivery is None:
                            return
                        algorithm_state, pit_state, step = delivery
                    rollout_state = jax.device_put(
                        actor_state.board(algorithm_state, pit_state, step),
                        SingleDeviceSharding(device),
                    )
                    before = rollout_state.step
                    unroll_key = jax.random.fold_in(key, rollout)
                    (rollout_state, trajectory), log = jax.block_until_ready(
                        self.unroll(rollout_state, unroll_key)
                    )
                    log = jax.device_put(log, replicated)
                    num_laps = rollout_state.step - before
                    actor_state = ActorState.alight(rollout_state)
                    rollout_queue.put((actor_state, trajectory, log, num_laps))
            except BaseException as error:
                rollout_queue.put(error)
                raise

        executor = ThreadPoolExecutor(
            max_workers=num_devices, thread_name_prefix="actor"
        )
        workers = [
            executor.submit(
                drive, index, device, actor_state, parameter_queue, rollout_queue
            )
            for index, (
                device,
                actor_state,
                parameter_queue,
                rollout_queue,
            ) in enumerate(zip(devices, state.actors, parameter_queues, rollout_queues))
        ]

        algorithm_state, pit_state, step = (
            state.algorithm_state,
            state.pit_state,
            state.step,
        )
        logs = []
        try:
            for update in range(num_updates):
                deliveries = [rollout_queue.get() for rollout_queue in rollout_queues]
                for delivery in deliveries:
                    if isinstance(delivery, BaseException):
                        raise delivery
                actors = [delivery[0] for delivery in deliveries]
                trajectories = [delivery[1] for delivery in deliveries]
                trajectory = Trajectory(
                    timesteps=concatenate(
                        [jax.device_put(t.timesteps, sharded) for t in trajectories], 1
                    ),
                    actions=concatenate(
                        [jax.device_put(t.actions, sharded) for t in trajectories], 1
                    ),
                    aux=concatenate(
                        [jax.device_put(t.aux, sharded) for t in trajectories], 1
                    ),
                    initial_carry=concatenate(
                        [
                            jax.device_put(t.initial_carry, carry_sharded)
                            for t in trajectories
                        ],
                        0,
                    ),
                    carry=concatenate(
                        [jax.device_put(t.carry, carry_sharded) for t in trajectories],
                        0,
                    ),
                )
                num_laps = sum(jax.device_get(delivery[3]) for delivery in deliveries)
                step = step + num_laps
                update_key = jax.device_put(
                    jax.random.fold_in(learner_key, update), replicated
                )
                (algorithm_state, pit_state), update_log = self.update(
                    algorithm_state, pit_state, update_key, trajectory
                )
                for parameter_queue in parameter_queues:
                    parameter_queue.put((algorithm_state, pit_state, step))
                log = concatenate([delivery[2] for delivery in deliveries])
                logs.append(log | update_log)
            for worker in workers:
                worker.result()
        finally:
            for parameter_queue in parameter_queues:
                parameter_queue.put(None)
            executor.shutdown(wait=False)
        return (
            SebulbaState(
                actors=tuple(actors),
                algorithm_state=algorithm_state,
                step=step,
                pit_state=pit_state,
            ),
            concatenate(logs),
        )

    def evaluate(self, state: SebulbaState, key: Key, num_steps: int) -> PyTree:
        rollout_length = num_steps // (
            self.environment.num_envs * self.environment.num_agents
        )
        if rollout_length < 1:
            raise ValueError(
                f"num_steps ({num_steps}) is less than one step of every "
                f"environment ({self.environment.num_envs} environments × "
                f"{self.environment.num_agents} agents)"
            )
        device, *_ = self.actor_mesh.devices.flat
        actor_state, *_ = state.actors
        rollout_state = actor_state.board(
            state.algorithm_state, state.pit_state, state.step
        )
        with jax.set_mesh(None):
            rollout_state, key = jax.device_put(
                (rollout_state, key), SingleDeviceSharding(device)
            )
            return self.assess(rollout_state, key, rollout_length)

    @partial(jax.jit, static_argnums=(0, 3))
    @lox.spool
    @partial(lox.strip, tags=["training"])
    def assess(self, state: RolloutState, key: Key, rollout_length: int) -> PyTree:
        env_key, rollout_key, lap_key, call_key = jax.random.split(key, 4)
        environment_state, timestep = self.environment.init(env_key)
        _, carry = self.algorithm.init(env_key, timestep)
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
        rollout_keys = jax.random.split(rollout_key, rollout_length)
        state, _ = jax.lax.scan(
            partial(self.rollout, temperature=0.0), state, rollout_keys
        )
        self.environment.close(state.environment_state)
        return state

    def close(self, state) -> PyTree:
        with jax.set_mesh(None):
            for actor_state in getattr(state, "actors", (state,)):
                self.environment.close(actor_state.environment_state)
        return state
