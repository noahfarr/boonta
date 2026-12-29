from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree

from .wrapper import Wrapper, WrapperState


def seat_timestep(timestep: Timestep, seat: int, axis: int = 1) -> Timestep:
    return jax.tree.map(
        lambda leaf: jnp.take(leaf, seat, axis=axis),
        timestep.replace(info=None),
    ).replace(info=timestep.info)


@struct.dataclass(frozen=True)
class OpponentState:
    params: PyTree
    step: Array


@dataclass(frozen=True)
class Opponent:
    algorithm: object

    def init(self, key: Key, timestep: Timestep) -> tuple[PyTree, PyTree]:
        state, carry = self.algorithm.init(key, timestep)
        return state.params, carry

    def step(
        self,
        params: PyTree,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[PyTree, PyTree, Array, PyTree]:
        _, carry, action, _ = self.algorithm.step(
            OpponentState(params=params, step=jnp.int32(0)),
            carry,
            key,
            timestep,
            temperature=temperature,
        )
        return params, carry, action, {}


@struct.dataclass(frozen=True)
class VersusState(WrapperState):
    opponents: PyTree = struct.field(metadata={"partition_spec": P()})


@dataclass
class Versus(Wrapper):
    opponent: object
    groups: int = 1
    seat: int = 0
    temperature: float = 1.0

    @property
    def opponent_seat(self) -> int:
        return 1 - self.seat

    def init(
        self, key: Key, timestep: Timestep
    ) -> tuple[VersusState, tuple[PyTree, PyTree]]:
        learner_key, opponent_key = jax.random.split(key)
        algorithm_state, learner_carry = self.algorithm.init(
            learner_key, seat_timestep(timestep, self.seat)
        )
        opponents, opponent_carry = self.opponent.init(
            opponent_key, seat_timestep(timestep, self.opponent_seat)
        )
        opponents = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (self.groups, *jnp.shape(leaf))),
            opponents,
        )
        state = VersusState(
            algorithm_state=algorithm_state,
            opponents=opponents,
        )
        return state, (learner_carry, opponent_carry)

    def step(
        self,
        state: VersusState,
        carry: tuple[PyTree, PyTree],
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[VersusState, tuple[PyTree, PyTree], Array, PyTree]:
        learner_carry, opponent_carry = carry
        learner_key, opponent_key = jax.random.split(key)
        algorithm_state, learner_carry, action, aux = self.algorithm.step(
            state.algorithm_state,
            learner_carry,
            learner_key,
            seat_timestep(timestep, self.seat),
            temperature,
        )
        opponent_carry, view = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.groups, *leaf.shape[1:]),
            (opponent_carry, seat_timestep(timestep, self.opponent_seat)),
        )
        _, opponent_carry, opponent_action, _ = jax.vmap(
            self.opponent.step,
            in_axes=(0, 1, 0, 1, None),
            out_axes=(0, 1, 1, 1),
        )(
            state.opponents,
            opponent_carry,
            jax.random.split(opponent_key, self.groups),
            view,
            self.temperature,
        )
        opponent_carry, opponent_action = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
            (opponent_carry, opponent_action),
        )
        actions = (
            (action, opponent_action) if self.seat == 0 else (opponent_action, action)
        )
        return (
            state.replace(algorithm_state=algorithm_state),
            (learner_carry, opponent_carry),
            jax.tree.map(lambda a, b: jnp.stack((a, b), axis=1), *actions),
            aux,
        )

    def update(
        self, state: VersusState, key: Key, trajectory: Trajectory
    ) -> tuple[VersusState, PyTree]:
        learner_initial_carry, _ = (
            trajectory.initial_carry
            if trajectory.initial_carry is not None
            else (None, None)
        )
        learner_carry, _ = (
            trajectory.carry if trajectory.carry is not None else (None, None)
        )
        seat_trajectory = Trajectory(
            timesteps=seat_timestep(trajectory.timesteps, self.seat, axis=2),
            actions=jax.tree.map(
                lambda leaf: jnp.take(leaf, self.seat, axis=2), trajectory.actions
            ),
            aux=trajectory.aux,
            initial_carry=learner_initial_carry,
            carry=learner_carry,
        )
        algorithm_state, aux = self.algorithm.update(
            state.algorithm_state, key, seat_trajectory
        )
        return state.replace(algorithm_state=algorithm_state), aux

    def set_opponents(
        self,
        state: VersusState,
        carry: tuple[PyTree, PyTree],
        key: Key,
        timestep: Timestep,
        opponents: PyTree,
    ) -> tuple[VersusState, tuple[PyTree, PyTree]]:
        opponents = jax.tree.map(
            lambda old, new: jnp.asarray(new, old.dtype), state.opponents, opponents
        )
        learner_carry, _ = carry
        _, opponent_carry = self.opponent.init(
            key, seat_timestep(timestep, self.opponent_seat)
        )
        return state.replace(opponents=opponents), (learner_carry, opponent_carry)
