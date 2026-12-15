from collections.abc import Callable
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
    def __init__(self, env, params, sample: Callable[[Key], PyTree]):
        self._env = env
        self._params = params
        self._sample = sample

    def start(self, level: PyTree, key: Key) -> Any:
        _, state = self._env.reset_env_to_level(key, level, self._params)
        return self.settle(state)

    def settle(self, state: Any) -> Any:
        return jax.tree.map(_strong_leaf, state)

    def cut(self, state: Any, reward: Array, done: Array) -> Array:
        unlimited = self._params.replace(max_steps_in_episode=jnp.iinfo(jnp.int32).max)
        return done & ~self._env.is_terminal(state, unlimited)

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
        truncated = self.cut(state, reward, done)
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
        return self._env.get_obs(state)

    def observation_space(self) -> Space:
        if hasattr(self._env, "observation_space"):
            return _convert_space(self._env.observation_space(self._params))
        shape = jax.eval_shape(self.init, jax.random.key(0))[1].obs
        return Space(shape=shape.shape, dtype=shape.dtype, low=-jnp.inf, high=jnp.inf)

    def action_space(self) -> Space:
        return _convert_space(self._env.action_space(self._params))

    def time_limit(self) -> int:
        return int(self._params.max_steps_in_episode)


CONTROL = {"CartPole": "cartpole", "Acrobot": "acrobot", "Pendulum": "pendulum"}


def control_generator(env_id: str) -> Callable[[Key], PyTree]:
    import importlib

    module = importlib.import_module(f"jaxued.environments.gymnax.{CONTROL[env_id]}")
    return module.make_level_generator()


def _make_control(env_id: str, max_steps_in_episode: int | None = None) -> JaxUED:
    import importlib

    module = importlib.import_module(f"jaxued.environments.gymnax.{CONTROL[env_id]}")
    env = getattr(module, env_id)()
    params = env.default_params
    if max_steps_in_episode is not None:
        params = params.replace(max_steps_in_episode=max_steps_in_episode)
    return JaxUED(env, params, control_generator(env_id))


def make(env_id: str, **kwargs) -> JaxUED:
    return _make_control(env_id, **kwargs)
