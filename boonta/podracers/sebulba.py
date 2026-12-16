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


def _acting(algorithm_state: PyTree) -> PyTree:
    return jax.tree.map(
        lambda leaf, spec: None if "data" in spec else leaf,
        algorithm_state,
        get_partition_spec(algorithm_state),
    )


@struct.dataclass(frozen=True)
class ActorState:
    timestep: Timestep
    environment_state: EnvState
    carry: PyTree = None
    algorithm_state: PyTree = None
    step: Array = None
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
    policy_lag: int = 1
    host_environment: bool = False
    threads_per_device: int = 1

    def __post_init__(self):
        self.threads, self.parameters, self.rollouts = [], [], []
        self.version, self.trained = 0, None
        if self.policy_lag < 0:
            raise ValueError(
                f"Expected policy_lag ({self.policy_lag}) to be at least 0."
            )
        if self.threads_per_device < 1:
            raise ValueError(
                f"Expected threads_per_device ({self.threads_per_device}) to be at "
                f"least 1."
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
    def unroll(self, state: ActorState, key: Key):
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

    def stop(self) -> None:
        for parameters in self.parameters:
            while not parameters.empty():
                parameters.get()
            parameters.put(None)
        for thread in self.threads:
            thread.join()
        self.threads, self.parameters, self.rollouts = [], [], []
        self.trained = None

    @property
    def actor_devices(self) -> list:
        return [
            device
            for device in self.actor_mesh.devices.flat
            for _ in range(self.threads_per_device)
        ]

    def environment_device(self, device):
        return jax.devices("cpu")[0] if self.host_environment else device

    @partial(jax.jit, static_argnums=0)
    @lox.spool
    @partial(lox.strip, tags=["evaluation"])
    def act(self, algorithm_state, carry, key, timestep):
        return self.algorithm.step(algorithm_state, carry, key, timestep, 1.0)

    @partial(jax.jit, static_argnums=(0, 4))
    @lox.spool
    @partial(lox.strip, tags=["evaluation"])
    def advance(self, state: ActorState, key: Key, action, first: bool):
        call_key, environment_key, lap_key = jax.random.split(key, 3)
        if first:
            state = self.pit(call_key, state)
        environment_state, timestep = self.environment.step(
            environment_key, state.environment_state, action
        )
        return self.lap(
            lap_key,
            state.replace(
                timestep=timestep,
                environment_state=environment_state,
                step=state.step
                + self.environment.num_envs * self.environment.num_agents,
            ),
        )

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
                pit_key, ActorState(timestep, None, carry, algorithm_state, step)
            )
            return algorithm_state, carry, pit_state, step

        def actor_init_fn(key, state):
            lap_key, step_key, call_key = jax.random.split(key, 3)
            state = state.replace(lap_state=self.lap.init(lap_key, state))
            return self.pit(call_key, self.lap(step_key, state))

        learner = jax.sharding.get_mesh()
        assert self.environment.num_envs % learner.shape["data"] == 0, (
            f"Expected num_envs ({self.environment.num_envs}) to be divisible by the "
            f"number of learner devices ({learner.shape['data']})."
        )
        environment_key, algorithm_key, pit_key, hook_key = jax.random.split(key, 4)
        devices = self.actor_devices

        with jax.set_mesh(None):
            environments = [
                jax.jit(self.environment.init)(
                    jax.device_put(
                        jax.random.fold_in(environment_key, index),
                        SingleDeviceSharding(self.environment_device(device)),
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
                    algorithm_state=_acting(algorithm_state),
                    step=step,
                    pit_state=pit_state,
                )
                actor_state = jax.jit(actor_init_fn)(
                    *jax.device_put(
                        (jax.random.fold_in(hook_key, index), actor_state),
                        SingleDeviceSharding(self.environment_device(device)),
                    )
                )
                num_steps += jax.device_get(actor_state.step) - initial_step
                actors.append(
                    actor_state.replace(
                        carry=jax.device_put(
                            actor_state.carry, SingleDeviceSharding(device)
                        ),
                        algorithm_state=None,
                        pit_state=None,
                        step=None,
                    )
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
            * self.threads_per_device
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

        def rollout_fn(device, state, key):
            on_device = SingleDeviceSharding(device)
            on_environment = SingleDeviceSharding(self.environment_device(device))
            algorithm_state, carry = jax.device_put(
                (state.algorithm_state, state.carry), on_device
            )
            timestep = jax.device_put(state.timestep, on_device)
            initial_carry = carry
            steps, logs = [], []
            for index, step_key in enumerate(
                jax.random.split(key, self.rollout_length)
            ):
                algorithm_key, environment_key = jax.random.split(step_key)
                (algorithm_state, carry, action, aux), act_log = self.act(
                    algorithm_state, carry, algorithm_key, timestep
                )
                state, advance_log = self.advance(
                    state,
                    jax.device_put(environment_key, on_environment),
                    jax.device_put(action, on_environment),
                    index == 0,
                )
                steps.append((timestep, action, aux))
                logs.append(act_log | jax.device_put(advance_log, on_device))
                timestep = jax.device_put(state.timestep, on_device)
            timesteps, actions, aux = jax.tree.map(
                lambda *leaves: jnp.stack(leaves), *steps
            )
            trajectory = Trajectory(
                timesteps=jax.tree.map(
                    lambda steps, last: jnp.concatenate([steps, last[None]]),
                    timesteps,
                    timestep,
                ),
                actions=actions,
                aux=aux,
                initial_carry=initial_carry,
                carry=carry,
            )
            log = jax.tree.map(lambda *leaves: jnp.stack(leaves), *logs)
            return (state.replace(carry=carry), trajectory), log

        def actor_fn(index, device, actor_state, parameters, rollouts):
            try:
                key = jax.random.fold_in(
                    jax.device_put(actor_key, SingleDeviceSharding(device)), index
                )
                for rollout in itertools.count():
                    received = parameters.get()
                    if received is None:
                        return
                    version, (algorithm_state, pit_state, step) = received
                    actor_state = jax.device_put(
                        actor_state.replace(
                            algorithm_state=algorithm_state,
                            pit_state=pit_state,
                            step=step,
                        ),
                        SingleDeviceSharding(self.environment_device(device)),
                    )
                    initial_step = actor_state.step
                    if self.host_environment:
                        (actor_state, trajectory), log = rollout_fn(
                            device, actor_state, jax.random.fold_in(key, rollout)
                        )
                    else:
                        (actor_state, trajectory), log = self.unroll(
                            actor_state, jax.random.fold_in(key, rollout)
                        )
                    rollouts.put(
                        (
                            version,
                            actor_state.replace(
                                algorithm_state=None, pit_state=None, step=None
                            ),
                            trajectory,
                            jax.device_put(log, NamedSharding(mesh, P())),
                            actor_state.step - initial_step,
                        )
                    )
            except BaseException as error:
                rollouts.put(error)

        if state is not self.trained:
            self.stop()
            devices = self.actor_devices
            self.version = 0
            self.parameters = [queue.Queue() for _ in devices]
            self.rollouts = [queue.Queue() for _ in devices]
            for parameters in self.parameters:
                for _ in range(self.policy_lag + 1):
                    parameters.put(
                        (
                            0,
                            (
                                _acting(state.algorithm_state),
                                state.pit_state,
                                state.step,
                            ),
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
                received = [rollouts.get() for rollouts in self.rollouts]
                for item in received:
                    if isinstance(item, BaseException):
                        raise item
                versions, actors, trajectories, actor_logs, rollout_steps = zip(
                    *received
                )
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
                step = step + sum(jax.device_get(rollout_steps))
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
                acting = _acting(algorithm_state)
                for parameters in self.parameters:
                    parameters.put((self.version, (acting, pit_state, step)))
                logs.append(
                    concatenate(actor_logs)
                    | update_log
                    | lox.logdict({"sebulba/policy_lag": lag})
                )
        except BaseException:
            self.stop()
            raise
        self.trained = SebulbaState(
            actors=tuple(actors),
            algorithm_state=algorithm_state,
            step=step,
            pit_state=pit_state,
        )
        return self.trained, concatenate(logs)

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

        def evaluate_fn(state: ActorState, key: Key) -> ActorState:
            reset_key, rollout_key, lap_key, call_key = jax.random.split(key, 4)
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
            rollout_keys = jax.random.split(rollout_key, rollout_length)
            state, _ = jax.lax.scan(
                partial(self.rollout, temperature=0.0), state, rollout_keys
            )
            self.environment.close(state.environment_state)
            return state

        device, *_ = self.actor_mesh.devices.flat
        actor_state, *_ = state.actors
        actor_state = actor_state.replace(
            algorithm_state=_acting(state.algorithm_state),
            pit_state=state.pit_state,
            step=state.step,
        )
        with jax.set_mesh(None):
            actor_state, key = jax.device_put(
                (actor_state, key), SingleDeviceSharding(device)
            )
            return jax.jit(lox.spool(lox.strip(evaluate_fn, tags=["training"])))(
                actor_state, key
            )

    def close(self, state) -> PyTree:
        self.stop()
        with jax.set_mesh(None):
            for actor_state in getattr(state, "actors", (state,)):
                self.environment.close(actor_state.environment_state)
        return state
