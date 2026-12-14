import jax
import jax.numpy as jnp

from boonta import Timestep
from boonta.utils import Array, Key, PyTree, broadcast

from .vectorize import Vectorize


class PoolAutoReset(Vectorize):

    def __init__(self, env, num_envs: int, size: int, seed: int = 0):
        super().__init__(env, num_envs=num_envs)
        assert size > 0
        self.size = size
        self.pool, self.initial = jax.jit(jax.vmap(env.init))(
            jax.random.split(jax.random.key(seed), size)
        )

    def draw(self, key: Key) -> tuple[PyTree, Timestep]:
        drawn = jax.random.randint(key, (self.num_envs,), 0, self.size)

        def take(leaf):
            return jnp.take(leaf, drawn, axis=0)

        return jax.tree.map(take, self.pool), jax.tree.map(take, self.initial)

    def init(self, key: Key) -> tuple[PyTree, Timestep]:
        return self.draw(key)

    def step(self, key: Key, state: PyTree, action: Array) -> tuple[PyTree, Timestep]:
        step_key, draw_key = jax.random.split(key)
        state, timestep = super().step(step_key, state, action)
        initial_state, initial_timestep = self.draw(draw_key)
        done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)

        def select(initial_leaf, leaf):
            return jnp.where(broadcast(done, leaf), initial_leaf, leaf)

        state = jax.tree.map(select, initial_state, state)
        obs = jax.tree.map(select, initial_timestep.obs, timestep.obs)
        return state, timestep.replace(obs=obs)
