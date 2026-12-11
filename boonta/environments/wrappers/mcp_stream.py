import jax
import jax.numpy as jnp
from flax import struct
from jax.custom_batching import sequential_vmap
from jax.experimental import io_callback

from boonta.utils import Timestep

from .mcp import MCP
from ..spaces import Space
from .wrapper import WrapperState


@struct.dataclass
class MCPStreamState(WrapperState):
    arguments: object
    cursor: object
    tokens: object
    read_cursor: object
    read_length: object
    steps: object
    ended: object


class MCPStream(MCP):
    def __init__(self, env, *, initial_to_tokens, max_tokens, on_turn=None, **kwargs):
        super().__init__(env, start=None, **kwargs)
        if self._capacity < 1 or max_tokens < 1:
            raise ValueError("Token capacities must be positive")
        self._initial_to_tokens = initial_to_tokens
        self._max_tokens = max_tokens
        self._on_turn = on_turn

    def init(self, key):
        env_state, initial = self._env.init(key)
        tokens = jnp.asarray(self._initial_to_tokens(initial.obs), jnp.int32)
        state = MCPStreamState(
            env_state, jnp.zeros(self._capacity, jnp.int32), jnp.int32(0), tokens,
            jnp.int32(1), jnp.sum(tokens != self._pad, dtype=jnp.int32),
            jnp.int32(0), jnp.bool_(False),
        )
        info = {**jax.tree.map(jnp.zeros_like, initial.info), "fired": jnp.float32(0),
                "reading": jnp.bool_(True), "token_limit": jnp.bool_(False), "generated": jnp.float32(0)}
        return state, initial.replace(obs=tokens[0], action=jnp.int32(0), info=info)

    def step(self, key, state, action):
        shapes = jax.eval_shape(
            self._env.step, key, state.env_state,
            jnp.zeros(self._env.action_space().shape, self._env.action_space().dtype),
        )[1]

        def advance(key, state, token):
            def blank(obs, reading=False, limit=False, generated=False):
                info = {**jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), shapes.info),
                        "fired": jnp.float32(0), "reading": jnp.bool_(reading), "token_limit": jnp.bool_(limit),
                        "generated": jnp.float32(generated)}
                return Timestep(obs, token, jnp.float32(0), jnp.bool_(False), jnp.bool_(limit), info)

            def read(state):
                obs = state.tokens[jnp.minimum(state.read_cursor, len(state.tokens) - 1)]
                return state.replace(read_cursor=state.read_cursor + 1), blank(obs, reading=True)

            def generate(state):
                def execute(state):
                    if self._on_turn is not None:
                        io_callback(self._on_turn, None, state.arguments, state.cursor, jnp.bool_(False))
                    env_state, timestep = self._env.step(key, state.env_state, self._to_action(state.arguments, state.cursor))
                    tokens = jnp.asarray(self._to_tokens(timestep.obs), jnp.int32)
                    info = {**timestep.info, "fired": jnp.float32(1), "reading": jnp.bool_(False),
                            "token_limit": jnp.bool_(False), "generated": jnp.float32(1)}
                    state = state.replace(
                        env_state=env_state, tokens=tokens, read_cursor=jnp.int32(1),
                        read_length=jnp.sum(tokens != self._pad, dtype=jnp.int32),
                        cursor=jnp.int32(0), ended=timestep.done,
                    )
                    return state, timestep.replace(obs=tokens[0], action=token, info=info)

                def collect(state):
                    return state.replace(arguments=state.arguments.at[state.cursor].set(token),
                                         cursor=state.cursor + 1), blank(token, generated=True)

                return jax.lax.cond(token == self._end, execute, collect, state)

            def active(state):
                return jax.lax.cond(state.read_cursor < state.read_length, read, generate, state)

            limit = (state.steps >= self._max_tokens - 1) | (
                (state.read_cursor >= state.read_length) & (state.cursor >= self._capacity) & (token != self._end))

            def stop(state):
                def finalize(state):
                    if self._on_turn is not None:
                        io_callback(self._on_turn, None, state.arguments, state.cursor, jnp.bool_(True))
                    if hasattr(self._env, "truncate"):
                        env_state, timestep = self._env.truncate(key, state.env_state)
                        info = {**timestep.info, "fired": jnp.float32(0), "reading": jnp.bool_(False),
                                "token_limit": jnp.bool_(True), "generated": jnp.float32(0)}
                        return state.replace(env_state=env_state, ended=jnp.bool_(True)), timestep.replace(
                            obs=jnp.int32(self._pad), action=token, info=info,
                        )
                    return state.replace(ended=jnp.bool_(True)), blank(jnp.int32(self._pad), limit=True)
                return jax.lax.cond(state.ended, lambda state: (state, blank(jnp.int32(self._pad))), finalize, state)

            state, timestep = jax.lax.cond(state.ended | limit, stop, active, state)
            return state.replace(steps=state.steps + 1), timestep

        if getattr(self._env, "requires_sequential_steps", False):
            advance = sequential_vmap(advance)
        return advance(key, state, jnp.asarray(action, jnp.int32))

    def observation_space(self):
        return Space(shape=(), dtype=jnp.int32, low=0, high=self._vocab_size - 1)

    def time_limit(self):
        return self._max_tokens
