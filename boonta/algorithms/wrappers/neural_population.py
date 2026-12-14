from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp
from flax import struct

from boonta.utils import Array, Key, PyTree, Timestep, Transition

from .wrapper import Wrapper, WrapperState


def condition(obs: PyTree, strategy: Array, opponent: Array) -> dict[str, PyTree]:
    obs = dict(obs) if isinstance(obs, Mapping) else {"observation": obs}
    return {**obs, "strategy": strategy, "opponent": opponent}


@dataclass(frozen=True)
class Conditioned:
    algorithm: object
    size: int

    def conditioned(
        self, strategy: Array, opponent: Array, timestep: Timestep
    ) -> Timestep:
        batch, *_ = timestep.terminated.shape
        return timestep.replace(
            obs=condition(
                timestep.obs,
                jnp.broadcast_to(strategy, (batch, self.size)),
                jnp.broadcast_to(opponent, (batch, self.size)),
            )
        )

    def init(self, key: Key, timestep: Timestep) -> tuple[PyTree, PyTree]:
        blank = jnp.zeros((self.size,), jnp.float32)
        return self.algorithm.init(key, self.conditioned(blank, blank, timestep))

    def step(
        self,
        state: tuple[PyTree, Array, Array],
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[tuple[PyTree, Array, Array], PyTree, Array, PyTree]:
        algorithm_state, strategy, opponent = state
        algorithm_state, carry, action, aux = self.algorithm.step(
            algorithm_state,
            carry,
            key,
            self.conditioned(strategy, opponent, timestep),
            temperature,
        )
        return (algorithm_state, strategy, opponent), carry, action, aux


@struct.dataclass
class NeuralPopulationState(WrapperState):
    strategies: Array
    members: Array
    opponents: Array

    @property
    def roles(self) -> dict[str, PyTree]:
        size, _ = self.strategies.shape
        return {
            f"policy:{index}": {
                "params": self.params,
                "strategy": self.strategies[index],
                "opponent": jnp.zeros((size,), jnp.float32),
            }
            for index in range(1, size)
        }


@dataclass
class NeuralPopulation(Wrapper):
    size: int = 8
    groups: int = 1

    def conditioned(self, strategy: Array, opponent: Array, timestep: Timestep) -> Timestep:
        *time, num_envs = timestep.terminated.shape
        groups, _ = strategy.shape

        def spread(rows):
            rows = jnp.tile(rows, (num_envs // groups, 1))
            return jnp.broadcast_to(rows, (*time, *rows.shape))

        return timestep.replace(obs=condition(timestep.obs, spread(strategy), spread(opponent)))

    def init(self, key: Key, timestep: Timestep) -> tuple[NeuralPopulationState, PyTree]:
        num_envs, *_ = timestep.terminated.shape
        assert num_envs % self.groups == 0, (
            f"num_envs ({num_envs}) must be divisible by groups ({self.groups})"
        )
        blank = jnp.zeros((self.groups, self.size), jnp.float32)
        algorithm_state, carry = self.algorithm.init(
            key, self.conditioned(blank, blank, timestep)
        )
        state = NeuralPopulationState(
            algorithm_state=algorithm_state,
            strategies=jnp.zeros((self.size, self.size), jnp.float32),
            members=jnp.zeros((self.groups,), jnp.int32),
            opponents=jnp.zeros((self.groups,), jnp.int32),
        )
        return state, carry

    def step(
        self,
        state: NeuralPopulationState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[NeuralPopulationState, PyTree, Array, PyTree]:
        strategy, opponent = state.strategies[state.members], state.strategies[state.opponents]
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state,
            carry,
            key,
            self.conditioned(strategy, opponent, timestep),
            temperature,
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def update(
        self, state: NeuralPopulationState, key: Key, transitions: Transition
    ) -> NeuralPopulationState:
        strategy, opponent = state.strategies[state.members], state.strategies[state.opponents]
        transitions = transitions.replace(
            first=self.conditioned(strategy, opponent, transitions.first),
            second=self.conditioned(strategy, opponent, transitions.second),
        )
        algorithm_state = self.algorithm.update(state.algorithm_state, key, transitions)
        return state.replace(algorithm_state=algorithm_state)

    def split(self, state: NeuralPopulationState) -> dict[str, tuple[object, PyTree]]:
        algorithm, algorithm_state = self.algorithm, state.algorithm_state
        while isinstance(algorithm, Wrapper) and not hasattr(algorithm, "split"):
            algorithm, algorithm_state = (
                algorithm.algorithm,
                algorithm_state.algorithm_state,
            )
        blank = jnp.zeros((self.size,), jnp.float32)
        return {
            f"policy:{index}": (
                Conditioned(algorithm, self.size),
                (algorithm_state, state.strategies[index], blank),
            )
            for index in range(1, self.size)
        }
