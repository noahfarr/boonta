from dataclasses import dataclass

import jax
import lox
from flax import struct

from boonta.utils import Array, Key, PyTree, Timestep, Transition

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class MagnetState(WrapperState):
    step: Array
    magnet_params: PyTree


@dataclass
class Magnet(Wrapper):
    coefficient: float = 0.01
    decay: float = 0.99

    def synchronize(self, state: MagnetState) -> MagnetState:
        return state.replace(
            algorithm_state=state.algorithm_state.replace(step=state.step)
        )

    def init(self, key: Key, timestep: Timestep) -> tuple[MagnetState, PyTree]:
        algorithm_state, carry = self.algorithm.init(key, timestep)
        state = MagnetState(
            algorithm_state=algorithm_state,
            step=algorithm_state.step,
            magnet_params=algorithm_state.params,
        )
        return state, carry

    def step(
        self,
        state: MagnetState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[MagnetState, PyTree, Array, PyTree]:
        state = self.synchronize(state)
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, carry, key, timestep, temperature
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def update(self, state: MagnetState, key: Key, transitions: Transition) -> MagnetState:
        state = self.synchronize(state)
        magnet, _ = self.algorithm.network.apply(
            state.magnet_params, transitions.first.obs, temperature=1.0
        )
        divergence = transitions.aux["log_prob"] - magnet.log_prob(transitions.second.action)
        lox.log({"magnet/divergence": divergence.mean()})
        transitions = transitions.replace(
            second=transitions.second.replace(
                reward=transitions.second.reward - self.coefficient * divergence
            )
        )
        algorithm_state = self.algorithm.update(state.algorithm_state, key, transitions)
        magnet_params = {
            **algorithm_state.params,
            "params": jax.tree.map(
                lambda magnet, param: self.decay * magnet + (1.0 - self.decay) * param,
                state.magnet_params["params"],
                algorithm_state.params["params"],
            ),
        }
        return state.replace(algorithm_state=algorithm_state, magnet_params=magnet_params)
