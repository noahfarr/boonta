import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp

from boonta import Timestep
from boonta.utils import Array, Key, PyTree

from .environment import Environment
from .spaces import Space


def _strong_leaf(leaf: Any) -> Array:
    return jnp.asarray(leaf, jnp.asarray(leaf).dtype)


def _convert_space(space) -> Space:
    from gymnax.environments import spaces as gymnax_spaces

    if isinstance(space, gymnax_spaces.Discrete):
        return Space(shape=(), dtype=jnp.int32, low=0, high=space.n - 1)
    return Space(shape=space.shape, dtype=space.dtype, low=space.low, high=space.high)


class JaxUED(Environment):
    def __init__(
        self,
        env,
        params,
        sample: Callable[[Key], PyTree],
        render: Callable[[Any, Any], Array] | None = None,
    ):
        self._env = env
        self._params = params
        self._sample = sample
        self._render = render

    def start(self, level: PyTree, key: Key) -> Any:
        _, state = self._env.reset_env_to_level(key, level, self._params)
        return self.settle(state)

    def settle(self, state: Any) -> Any:
        return jax.tree.map(_strong_leaf, state)

    def init(self, key: Key) -> tuple[Any, Timestep]:
        state = self.start(self._sample(key), jax.random.fold_in(key, 1))
        action_space = self.action_space()
        action = jnp.zeros(action_space.shape, action_space.dtype)
        _, shapes = jax.eval_shape(self.step, key, state, action)
        timestep = Timestep(
            obs=self.observe(state),
            reward=jnp.zeros(shapes.reward.shape, shapes.reward.dtype),
            terminated=jnp.ones(shapes.terminated.shape, shapes.terminated.dtype),
            truncated=jnp.zeros(shapes.truncated.shape, shapes.truncated.dtype),
            info=jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes.info
            ),
        )
        return state, timestep

    def step(self, key: Key, state: Any, action: Array) -> tuple[Any, Timestep]:
        _, state, reward, done, info = self._env.step_env(
            key, state, action, self._params
        )
        state = self.settle(state)
        reward = jnp.asarray(reward, jnp.float32)
        truncated = done & (state.time >= self._params.max_steps_in_episode)
        timestep = Timestep(
            obs=self.observe(state),
            reward=reward,
            terminated=done & ~truncated,
            truncated=truncated,
            info=info,
        )
        return state, timestep

    def update(self, state: Any, key: Key, theta: PyTree = None, **kwargs) -> Any:
        if theta is None:
            return state
        return self.start(theta, key)

    def observe(self, state: Any) -> PyTree:
        obs = self._env.get_obs(state)
        if dataclasses.is_dataclass(obs):
            return {
                field.name: getattr(obs, field.name)
                for field in dataclasses.fields(obs)
            }
        return obs

    def observation_space(self) -> PyTree:
        if hasattr(self._env, "observation_space"):
            return _convert_space(self._env.observation_space(self._params))

        def space(leaf) -> Space:
            if jnp.issubdtype(leaf.dtype, jnp.integer):
                bounds = jnp.iinfo(leaf.dtype)
                return Space(leaf.shape, leaf.dtype, bounds.min, bounds.max)
            return Space(leaf.shape, leaf.dtype, -jnp.inf, jnp.inf)

        _, timestep = jax.eval_shape(self.init, jax.random.key(0))
        return jax.tree.map(space, timestep.obs)

    def render(self, state: Any) -> Array:
        if self._render is None:
            return super().render(state)
        return self._render(getattr(state, "unwrapped", state), self._params)

    def action_space(self) -> Space:
        return _convert_space(self._env.action_space(self._params))

    def time_limit(self) -> int:
        return int(self._params.max_steps_in_episode)


CONTROL = {"CartPole": "cartpole", "Acrobot": "acrobot", "Pendulum": "pendulum"}


def maze_generator(
    height: int = 13, width: int = 13, n_walls: int = 25
) -> Callable[[Key], PyTree]:
    from jaxued.environments.maze import make_level_generator

    return make_level_generator(height, width, n_walls)


def _prefab_sampler(
    names: Sequence[str], height: int = 13, width: int = 13
) -> Callable[[Key], PyTree]:
    from jaxued.environments.maze.level import Level, prefabs

    levels = Level.stack(
        [Level.from_str(prefabs[name]).pad_to_shape(height, width) for name in names]
    )

    def sample(key: Key) -> PyTree:
        index = jax.random.randint(key, (), 0, len(names))
        return jax.tree.map(lambda leaf: leaf[index], levels)

    return sample


def control_generator(env_id: str) -> Callable[[Key], PyTree]:
    import importlib

    module = importlib.import_module(f"jaxued.environments.gymnax.{CONTROL[env_id]}")
    return module.make_level_generator()


def _make_maze(
    env_id: str = "Maze",
    height: int = 13,
    width: int = 13,
    n_walls: int = 25,
    agent_view_size: int = 5,
    see_agent: bool = False,
    normalize_obs: bool = True,
    fully_obs: bool = False,
    penalize_time: bool = True,
    max_steps_in_episode: int = 250,
    levels: Sequence[str] | None = None,
) -> JaxUED:
    from jaxued.environments import maze

    kind = getattr(maze, env_id)
    env = kind(
        max_height=height,
        max_width=width,
        agent_view_size=agent_view_size,
        see_agent=see_agent,
        normalize_obs=normalize_obs,
        fully_obs=fully_obs,
        penalize_time=penalize_time,
    )
    params = env.default_params.replace(max_steps_in_episode=max_steps_in_episode)
    if levels:
        sample = _prefab_sampler(levels, height, width)
    else:
        sample = maze_generator(height, width, n_walls)
    return JaxUED(env, params, sample, render=maze.MazeRenderer(env).render_state)


def _make_control(env_id: str, max_steps_in_episode: int | None = None) -> JaxUED:
    import importlib

    module = importlib.import_module(f"jaxued.environments.gymnax.{CONTROL[env_id]}")
    env = getattr(module, env_id)()
    params = env.default_params
    if max_steps_in_episode is not None:
        params = params.replace(max_steps_in_episode=max_steps_in_episode)
    return JaxUED(env, params, control_generator(env_id))


def make(env_id: str = "Maze", **kwargs):
    if env_id in CONTROL:
        return _make_control(env_id, **kwargs)
    return _make_maze(env_id, **kwargs)
