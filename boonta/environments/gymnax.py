import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from boonta import Timestep
from boonta.utils import Array, Key

from .environment import Environment
from .spaces import Space
from .wrappers import WrapperState

warnings.filterwarnings(
    "ignore",
    message="scatter inputs have incompatible types: cannot safely cast value from dtype=.* to dtype=bool",
    category=FutureWarning,
)


@struct.dataclass
class GymnaxState(WrapperState):
    params: Any


class Gymnax(Environment):
    def __init__(self, env, params):
        self._env = env
        self._params = params
        self._visualizer = None

    def init(self, key: Key) -> tuple[GymnaxState, Timestep]:
        obs, env_state = self._env.reset_env(key, self._params)
        env_state = jax.tree.map(
            lambda leaf: jnp.asarray(leaf, jnp.result_type(leaf)), env_state
        )
        state = GymnaxState(env_state=env_state, params=self._params)
        action_space = self.action_space()
        action = jnp.zeros(action_space.shape, action_space.dtype)
        _, shapes = jax.eval_shape(self.step, key, state, action)
        timestep = Timestep(
            obs=obs,
            reward=jnp.zeros(shapes.reward.shape, shapes.reward.dtype),
            terminated=jnp.ones(shapes.terminated.shape, shapes.terminated.dtype),
            truncated=jnp.zeros(shapes.truncated.shape, shapes.truncated.dtype),
            info=jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes.info
            ),
        )
        return state, timestep

    def step(
        self, key: Key, state: GymnaxState, action: Array
    ) -> tuple[GymnaxState, Timestep]:
        obs, env_state, reward, terminated, info = self._env.step_env(
            key, state.env_state, action, state.params
        )
        timestep = Timestep(
            obs=obs,
            reward=jnp.asarray(reward, jnp.result_type(reward)),
            terminated=terminated,
            truncated=self._env.is_truncated(env_state, state.params),
            info=jax.tree.map(lambda leaf: jnp.asarray(leaf, leaf.dtype), info),
        )
        return GymnaxState(env_state=env_state, params=state.params), timestep

    def observation_space(self) -> Space:
        space = self._env.observation_space(self._params)
        return Space(
            shape=space.shape, dtype=space.dtype, low=space.low, high=space.high
        )

    def action_space(self) -> Space:
        from gymnax.environments import spaces as gymnax_spaces

        space = self._env.action_space(self._params)

        if isinstance(space, gymnax_spaces.Discrete):
            return Space(shape=space.shape, dtype=space.dtype, low=0, high=space.n - 1)
        return Space(
            shape=space.shape, dtype=space.dtype, low=space.low, high=space.high
        )

    def observe(self, state: GymnaxState) -> Array:
        return self._env.get_obs(state.env_state, state.params)

    def time_limit(self) -> int:
        return int(self._params.max_steps_in_episode)

    def render(self, state: Any) -> np.ndarray:
        state = getattr(state, "unwrapped", state)
        if self._visualizer is None:
            import matplotlib.pyplot as plt
            from gymnax.visualize import Visualizer
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            visualizer = Visualizer(self._env, self._params, [state])
            try:
                visualizer.init()
            finally:
                plt.close(visualizer.fig)
            if not hasattr(visualizer, "im"):
                raise NotImplementedError(
                    f"Gymnax has no renderer for {self._env.name}."
                )
            FigureCanvasAgg(visualizer.fig)
            self._visualizer = visualizer
        else:
            self._visualizer.state_seq = [state]
            self._visualizer.update(0)

        visualizer = self._visualizer
        visualizer.fig.canvas.draw()
        image = np.asarray(visualizer.fig.canvas.buffer_rgba())[..., :3]
        left, bottom, right, top = np.round(
            visualizer.ax.get_window_extent().extents
        ).astype(int)
        height, *_ = image.shape
        return image[height - top : height - bottom, left:right].copy()


def make(env_id, params=None, **kwargs):
    import gymnax

    env, env_params = gymnax.make(env_id, **kwargs)
    if params:
        env_params = env_params.replace(**params)
    return Gymnax(env, env_params)
