from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct
from jax.custom_batching import sequential_vmap

from boonta.utils import Array, Key, Timestep

from ..spaces import Space
from .wrapper import Wrapper, WrapperState


@struct.dataclass
class MCPState(WrapperState):
    active: Array
    arguments: Array
    cursor: Array


class MCP(Wrapper):
    def __init__(
        self,
        env,
        *,
        to_action: Callable,
        to_tokens: Callable,
        start: int | None,
        end: int,
        pad: int,
        vocab_size: int,
        capacity: int,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...] = (),
        tokens_per_call: int = 32,
    ):
        super().__init__(env)
        self._to_action = to_action
        self._to_tokens = to_tokens
        self._start = start
        self._end = end
        self._pad = pad
        self._vocab_size = vocab_size
        self._capacity = capacity
        self._observation_shape = observation_shape
        self._action_shape = action_shape
        self._tokens_per_call = tokens_per_call

    def init(self, key: Key) -> tuple[MCPState, Timestep]:
        env_state, _ = self._env.init(key)
        state = MCPState(
            env_state=env_state,
            active=jnp.bool_(False),
            arguments=jnp.zeros(self._capacity, jnp.int32),
            cursor=jnp.int32(0),
        )
        action = jnp.int32(0)
        _, shapes = jax.eval_shape(self.step, key, state, action)
        timestep = Timestep(
            obs=jnp.full(self._observation_shape, self._pad, jnp.int32),
            action=action,
            reward=jnp.zeros(shapes.reward.shape, shapes.reward.dtype),
            terminated=jnp.ones(shapes.terminated.shape, shapes.terminated.dtype),
            truncated=jnp.zeros(shapes.truncated.shape, shapes.truncated.dtype),
            info=jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes.info
            ),
        )
        return state, timestep

    def step(
        self,
        key: Key,
        state: MCPState,
        action: Array,
    ) -> tuple[MCPState, Timestep]:
        token = jnp.asarray(action, jnp.int32)
        is_start = token == self._start
        is_end = token == self._end

        active = jnp.where(is_start, True, state.active)
        cursor = jnp.where(is_start, jnp.int32(0), state.cursor)
        arguments = jnp.where(
            is_start, jnp.zeros_like(state.arguments), state.arguments
        )

        collect = active & ~is_start & ~is_end & (cursor < self._capacity)
        index = jnp.clip(cursor, 0, self._capacity - 1)
        arguments = jnp.where(collect, arguments.at[index].set(token), arguments)
        cursor = jnp.where(collect, cursor + 1, cursor)

        fire = active & is_end

        shapes = jax.eval_shape(
            self._env.step, key, state.env_state,
            jnp.zeros(self._env.action_space().shape, self._env.action_space().dtype),
        )[1]

        def execute(operand):
            key, env_state, arguments, cursor, token = operand
            env_state, timestep = self._env.step(key, env_state, self._to_action(arguments, cursor))
            return env_state, timestep.replace(obs=jnp.asarray(self._to_tokens(timestep.obs), jnp.int32), action=token)

        def idle(operand):
            return operand[1], Timestep(
                obs=jnp.full(self._observation_shape, self._pad, jnp.int32), action=operand[4],
                reward=jnp.zeros(shapes.reward.shape, shapes.reward.dtype),
                terminated=jnp.zeros(shapes.terminated.shape, shapes.terminated.dtype),
                truncated=jnp.zeros(shapes.truncated.shape, shapes.truncated.dtype),
                info=jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), shapes.info),
            )

        def advance(fire, operand):
            return jax.lax.cond(fire, execute, idle, operand)

        if getattr(self._env, "requires_sequential_steps", False):
            advance = sequential_vmap(advance)
        env_state, timestep = advance(fire, (key, state.env_state, arguments, cursor, token))

        state = MCPState(
            env_state=env_state,
            active=jnp.where(fire, jnp.bool_(False), active),
            arguments=arguments,
            cursor=jnp.where(fire, jnp.int32(0), cursor),
        )
        timestep = timestep.replace(info={**timestep.info, "fired": fire.astype(jnp.float32)})
        return state, timestep

    def observation_space(self) -> Space:
        return Space(
            shape=self._observation_shape,
            dtype=jnp.int32,
            low=0,
            high=self._vocab_size - 1,
        )

    def action_space(self) -> Space:
        return Space(
            shape=self._action_shape, dtype=jnp.int32, low=0, high=self._vocab_size - 1
        )

    def action_mask(self, state: MCPState) -> Array:
        return jnp.ones((*self._action_shape, self._vocab_size), dtype=bool)

    def observe(self, state: MCPState) -> Array:
        raise NotImplementedError

    def time_limit(self) -> int:
        return int(self._env.time_limit()) * self._tokens_per_call
