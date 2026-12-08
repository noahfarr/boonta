import jax
import jax.numpy as jnp

from boonta.utils import Array, Key, PyTree, Timestep

from .environment import Environment
from .spaces import Space


def _to_boonta_space(space):
    import crucibles

    return jax.tree.map(
        lambda s: Space(shape=s.shape, dtype=s.dtype, low=s.low, high=s.high),
        space,
        is_leaf=lambda x: isinstance(x, crucibles.Space),
    )


class CruciblesEnvironment(Environment):
    def __init__(self, env):
        self._env = env
        self.num_agents = env.num_agents
        self.teams = tuple(getattr(env, "teams", range(env.num_agents)))
        self._obs_space = _to_boonta_space(env.observation_space())
        self._act_space = _to_boonta_space(env.action_space())

    def init(self, key: Key) -> tuple[PyTree, Timestep]:
        state, timestep = self._env.init(key)
        action = jnp.zeros(self._act_space.shape, dtype=self._act_space.dtype)
        return state, Timestep(
            obs=timestep.observation,
            action=action,
            reward=timestep.reward,
            terminated=timestep.terminated,
            truncated=timestep.truncated,
            info=timestep.info,
        )

    def step(self, key: Key, state: PyTree, action: Array) -> tuple[PyTree, Timestep]:
        state, timestep = self._env.step(key, state, action)
        return state, Timestep(
            obs=timestep.observation,
            action=action,
            reward=timestep.reward,
            terminated=timestep.terminated,
            truncated=timestep.truncated,
            info=timestep.info,
        )

    def observation_space(self):
        return self._obs_space

    def action_space(self):
        return self._act_space

    def action_mask(self, state: PyTree) -> Array | None:
        return self._env.action_mask(state)

    def observe(self, state: PyTree) -> PyTree:
        return self._env.observe(state)

    def time_limit(self) -> int:
        return self._env.time_limit()

    def render(self, state: PyTree, **kwargs):
        return self._env.render(state, **kwargs)


def make(env_id: str, **kwargs) -> CruciblesEnvironment:
    import crucibles

    return CruciblesEnvironment(crucibles.make(env_id, **kwargs))
