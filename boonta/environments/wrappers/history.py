import jax.numpy as jnp
from flax import struct

from boonta import Timestep
from boonta.utils import Array, Key

from ..spaces import Space
from .wrapper import Wrapper, WrapperState


@struct.dataclass
class HistoryState(WrapperState):
    action: Array
    reward: Array


class History(Wrapper):
    def observation_space(self) -> dict[str, Space]:
        action_space = self._env.action_space()
        return {
            "obs": self._env.observation_space(),
            "action": Space(
                shape=action_space.shape,
                dtype=action_space.dtype,
                low=action_space.low,
                high=action_space.high,
            ),
            "reward": Space(shape=(), dtype=jnp.float32, low=-jnp.inf, high=jnp.inf),
        }

    def observe(self, state: HistoryState) -> dict[str, Array]:
        return {
            "obs": self._env.observe(state.env_state),
            "action": state.action,
            "reward": state.reward,
        }

    def init(self, key: Key) -> tuple[HistoryState, Timestep]:
        env_state, timestep = self._env.init(key)
        action_space = self._env.action_space()
        action = jnp.zeros(action_space.shape, action_space.dtype)
        reward = jnp.zeros_like(timestep.reward, jnp.float32)
        state = HistoryState(env_state, action, reward)
        return state, timestep.replace(obs=self.observe(state))

    def step(
        self, key: Key, state: HistoryState, action: Array
    ) -> tuple[HistoryState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        done = timestep.done
        action = jnp.where(done, jnp.zeros_like(state.action), action)
        reward = jnp.where(done, 0.0, timestep.reward).astype(jnp.float32)
        state = HistoryState(env_state, action.astype(state.action.dtype), reward)
        return state, timestep.replace(obs=self.observe(state))
