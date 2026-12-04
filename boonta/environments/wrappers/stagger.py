import jax
import jax.numpy as jnp
from flax import struct

from boonta.utils import Array, Key, Timestep, broadcast

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class StaggerState(WrapperState):
    budget: Array


class Stagger(Wrapper):
    def __init__(self, env, spread: int):
        super().__init__(env)
        self.spread = spread

    def init(self, key: Key) -> tuple[StaggerState, Timestep]:
        env_key, _ = jax.random.split(key)
        env_state, timestep = self._env.init(env_key)
        num_envs, *_ = jnp.shape(timestep.truncated)
        budget = self.spread - 1 - jnp.arange(num_envs) * self.spread // num_envs
        return StaggerState(env_state, budget), timestep

    def step(
        self, key: Key, state: StaggerState, action: Array
    ) -> tuple[StaggerState, Timestep]:
        step_key, reset_key = jax.random.split(key)
        env_state, timestep = self._env.step(step_key, state.env_state, action)

        done = timestep.done.astype(bool).reshape(*state.budget.shape, -1).all(axis=-1)
        fire = (state.budget == 0) & ~done

        def reset():
            return self._env.reset(reset_key, state.env_state)

        def skip():
            return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), jax.eval_shape(reset))

        initial_env_state, initial_timestep = jax.lax.cond(fire.any(), reset, skip)

        def select(initial_leaf, leaf):
            return jnp.where(broadcast(fire, leaf), initial_leaf, leaf)

        env_state = jax.tree.map(select, initial_env_state, env_state)
        obs = jax.tree.map(select, initial_timestep.obs, timestep.obs)
        truncated = timestep.truncated | broadcast(fire, timestep.truncated).astype(
            timestep.truncated.dtype
        )
        budget = jnp.where(state.budget < 0, state.budget, state.budget - 1)

        return StaggerState(env_state, budget), timestep.replace(
            obs=obs, truncated=truncated
        )
