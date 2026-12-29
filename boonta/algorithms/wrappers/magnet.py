from dataclasses import dataclass

import jax
import lox
from flax import struct

from boonta import Timestep, Trajectory
from boonta.utils import Array, Key, PyTree

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class MagnetState(WrapperState):
    magnet_params: PyTree


@dataclass
class Magnet(Wrapper):
    coefficient: float = 0.01
    decay: float = 0.99

    def init(self, key: Key, timestep: Timestep) -> tuple[MagnetState, PyTree]:
        algorithm_state, carry = self.algorithm.init(key, timestep)
        state = MagnetState(
            algorithm_state=algorithm_state,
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
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, carry, key, timestep, temperature
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def update(
        self, state: MagnetState, key: Key, trajectory: Trajectory
    ) -> tuple[MagnetState, PyTree]:
        magnet, _ = self.algorithm.network.apply(
            state.magnet_params, trajectory.observations, temperature=1.0
        )
        divergence = trajectory.aux["log_prob"] - magnet.log_prob(trajectory.actions)
        lox.log({"magnet/divergence": divergence.mean()})
        trajectory = trajectory.replace(
            timesteps=trajectory.timesteps.replace(
                reward=trajectory.timesteps.reward.at[1:].set(
                    trajectory.rewards - self.coefficient * divergence
                )
            )
        )
        algorithm_state, aux = self.algorithm.update(
            state.algorithm_state, key, trajectory
        )
        magnet_params = {
            **algorithm_state.params,
            "params": jax.tree.map(
                lambda magnet, param: self.decay * magnet + (1.0 - self.decay) * param,
                state.magnet_params["params"],
                algorithm_state.params["params"],
            ),
        }
        return (
            state.replace(
                algorithm_state=algorithm_state, magnet_params=magnet_params
            ),
            aux,
        )
