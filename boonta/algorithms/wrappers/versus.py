from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.utils import Array, Key, PyTree, Timestep, Transition, join_seats

from .wrapper import Wrapper, WrapperState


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
    step: Array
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

    def synchronize(self, state: VersusState) -> VersusState:
        return state.replace(
            algorithm_state=state.algorithm_state.replace(step=state.step)
        )

    def init(
        self, key: Key, timestep: Timestep
    ) -> tuple[VersusState, tuple[PyTree, PyTree]]:
        learner_key, opponent_key = jax.random.split(key)
        algorithm_state, learner_carry = self.algorithm.init(
            learner_key, timestep.seat(self.seat)
        )
        opponents, opponent_carry = self.opponent.init(
            opponent_key, timestep.seat(self.opponent_seat)
        )
        opponents = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (self.groups, *jnp.shape(leaf))),
            opponents,
        )
        state = VersusState(
            algorithm_state=algorithm_state,
            step=algorithm_state.step,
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
        state = self.synchronize(state)
        learner_carry, opponent_carry = carry
        learner_key, opponent_key = jax.random.split(key)
        algorithm_state, learner_carry, action, aux = self.algorithm.step(
            state.algorithm_state,
            learner_carry,
            learner_key,
            timestep.seat(self.seat),
            temperature,
        )
        opponent_carry, view = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.groups, *leaf.shape[1:]),
            (opponent_carry, timestep.seat(self.opponent_seat)),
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
        return (
            state.replace(algorithm_state=algorithm_state),
            (learner_carry, opponent_carry),
            join_seats(action, opponent_action, self.seat),
            aux,
        )

    def update(
        self, state: VersusState, key: Key, transitions: Transition
    ) -> VersusState:
        state = self.synchronize(state)
        seat_transitions = transitions.replace(
            first=transitions.first.seat(self.seat, axis=2),
            second=transitions.second.seat(self.seat, axis=2),
        )
        algorithm_state = self.algorithm.update(
            state.algorithm_state, key, seat_transitions
        )
        return state.replace(algorithm_state=algorithm_state)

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
        _, opponent_carry = self.opponent.init(key, timestep.seat(self.opponent_seat))
        return state.replace(opponents=opponents), (learner_carry, opponent_carry)
