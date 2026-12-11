import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.custom_batching import sequential_vmap

from boonta.utils import Array, Key, Timestep

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class PromptState(WrapperState):
    cursor: Array


class Prompt(Wrapper):
    def __init__(self, env, prompt: Array, pad: int):
        super().__init__(env)
        self._length, *_ = env.observation_space().shape
        prompt = np.asarray(prompt, np.int32)
        self._prompt_length = len(prompt)
        self._chunks = max(int(np.ceil(len(prompt) / self._length)), 1)
        self._prompt = jnp.asarray(
            np.pad(
                prompt,
                (0, self._chunks * self._length - len(prompt)),
                constant_values=pad,
            )
        )

    def init(self, key: Key) -> tuple[PromptState, Timestep]:
        env_state, timestep = self._env.init(key)
        state = PromptState(env_state=env_state, cursor=jnp.int32(self._length))
        return state, timestep.replace(obs=self._prompt[: self._length])

    def step(
        self,
        key: Key,
        state: PromptState,
        action: Array,
    ) -> tuple[PromptState, Timestep]:
        reading = state.cursor < self._prompt_length
        chunk = jax.lax.dynamic_slice_in_dim(self._prompt, state.cursor, self._length)

        shapes = jax.eval_shape(self._env.step, key, state.env_state, action)[1]

        def read(operand):
            return operand[1], Timestep(
                obs=operand[3], action=operand[2],
                reward=jnp.zeros(shapes.reward.shape, shapes.reward.dtype),
                terminated=jnp.zeros(shapes.terminated.shape, shapes.terminated.dtype),
                truncated=jnp.zeros(shapes.truncated.shape, shapes.truncated.dtype),
                info=jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), shapes.info),
            )

        def advance(reading, operand):
            return jax.lax.cond(reading, read, lambda values: self._env.step(*values[:3]), operand)

        if getattr(self._env, "requires_sequential_steps", False):
            advance = sequential_vmap(advance)
        env_state, timestep = advance(reading, (key, state.env_state, action, chunk))
        cursor = state.cursor + jnp.where(reading, self._length, 0)
        return PromptState(env_state=env_state, cursor=cursor), timestep

    def observe(self, state: PromptState) -> Array:
        raise NotImplementedError

    def time_limit(self) -> int:
        return int(self._env.time_limit()) + self._chunks
