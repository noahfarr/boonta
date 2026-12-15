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


class _Board:
    def __init__(self, keep: int):
        self.keep = keep
        self.condition = threading.Condition()
        self.versions = {}
        self.latest = -1
        self.closed = False

    def publish(self, version: int, parameters) -> None:
        with self.condition:
            self.versions[version] = parameters
            self.latest = version
            for old in [old for old in self.versions if old <= version - self.keep]:
                del self.versions[old]
            self.condition.notify_all()

    def fetch(self, version: int | None):
        with self.condition:
            needed = 0 if version is None else max(version, 0)
            self.condition.wait_for(lambda: self.closed or self.latest >= needed)
            if self.closed:
                return None
            chosen = self.latest if version is None else needed
            return chosen, self.versions[chosen]

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class _Pipeline:
    def __init__(self, sebulba, state, key):
        lag = sebulba.policy_lag
        devices = list(sebulba.actor_mesh.devices.flat)
        self.mesh = jax.sharding.get_mesh()
        self.board = _Board(1 if lag is None else lag + 1)
        self.queues = [queue.Queue(maxsize=max(lag or 0, 1)) for _ in devices]
        self.state = state
        self.version = 0
        self.board.publish(0, (state.algorithm_state, state.pit_state, state.step))
        self.threads = [
            threading.Thread(
                target=self.act,
                args=(sebulba, index, device, actor_state, key),
                name=f"actor-{index}",
                daemon=True,
            )
            for index, (device, actor_state) in enumerate(zip(devices, state.actors))
        ]
        for thread in self.threads:
            thread.start()

    def act(self, sebulba, index, device, actor_state, key):
        rollouts = self.queues[index]
        try:
            key = jax.random.fold_in(
                jax.device_put(key, SingleDeviceSharding(device)), index
            )
            for rollout in itertools.count():
                fetched = self.board.fetch(
                    None if sebulba.policy_lag is None else rollout - sebulba.policy_lag
                )
                if fetched is None:
                    return
                version, parameters = fetched
                actor_state, played = sebulba.play(
                    device,
                    actor_state,
                    parameters,
                    jax.random.fold_in(key, rollout),
                    self.mesh,
                )
                rollouts.put((version, actor_state, played))
        except BaseException as error:
            rollouts.put(error)

    def receive(self):
        received = [rollouts.get() for rollouts in self.queues]
        for item in received:
            if isinstance(item, BaseException):
                raise item
        return zip(*received)

    def stop(self) -> None:
        self.board.close()
        for thread, rollouts in zip(self.threads, self.queues):
            while thread.is_alive():
                try:
                    rollouts.get(timeout=0.1)
                except queue.Empty:
                    pass
            thread.join()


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
    policy_lag: int | None = 1

    def __post_init__(self):
        self.pipeline = None
        if self.policy_lag is not None and self.policy_lag < 0:
            raise ValueError(
                f"Expected policy_lag ({self.policy_lag}) to be at least 0, or None."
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

    def play(self, device, actor_state, parameters, key, mesh):
        algorithm_state, pit_state, step = parameters
        actor_state = jax.device_put(
            actor_state.replace(
                algorithm_state=algorithm_state, pit_state=pit_state, step=step
            ),
            SingleDeviceSharding(device),
        )
        initial_step = actor_state.step
        (actor_state, trajectory), log = jax.block_until_ready(
            self.unroll(actor_state, key)
        )
        rollout = (
            trajectory,
            jax.device_put(log, NamedSharding(mesh, P())),
            actor_state.step - initial_step,
        )
        return actor_state.replace(
            algorithm_state=None, pit_state=None, step=None
        ), rollout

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
        devices = list(self.actor_mesh.devices.flat)

        with jax.set_mesh(None):
            environments = [
                jax.jit(self.environment.init)(
                    jax.device_put(
                        jax.random.fold_in(environment_key, index),
                        SingleDeviceSharding(device),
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
                    algorithm_state=algorithm_state,
                    step=step,
                    pit_state=pit_state,
                )
                actor_state = jax.jit(actor_init_fn)(
                    *jax.device_put(
                        (jax.random.fold_in(hook_key, index), actor_state),
                        SingleDeviceSharding(device),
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
        if self.pipeline is None or self.pipeline.state is not state:
            self.stop()
            self.pipeline = _Pipeline(self, state, actor_key)
        pipeline = self.pipeline

        algorithm_state, pit_state, step = (
            state.algorithm_state,
            state.pit_state,
            state.step,
        )
        logs = []
        try:
            for update in range(num_updates):
                versions, actors, rollouts = pipeline.receive()
                trajectories, actor_logs, rollout_steps = zip(*rollouts)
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
                    [pipeline.version - sum(versions) / len(versions)], jnp.float32
                )
                pipeline.version += 1
                pipeline.board.publish(
                    pipeline.version, (algorithm_state, pit_state, step)
                )
                logs.append(
                    concatenate(actor_logs)
                    | update_log
                    | lox.logdict({"sebulba/policy_lag": lag})
                )
        except BaseException:
            self.stop()
            raise
        pipeline.state = SebulbaState(
            actors=tuple(actors),
            algorithm_state=algorithm_state,
            step=step,
            pit_state=pit_state,
        )
        return pipeline.state, concatenate(logs)

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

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
            algorithm_state=state.algorithm_state,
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
