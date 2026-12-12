from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.utils import Array, Key, PyTree, Timestep

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class OpponentState(WrapperState):
    params: PyTree = struct.field(metadata={"partition_spec": P()})
    carry: PyTree
    joint: Timestep


def stack(action: Array, rival: Array) -> Array:
    return jnp.stack([action, rival], axis=-1)


def first(leaf: Array) -> Array:
    return jnp.take(leaf, 0, axis=-1)


class Opponent(Wrapper):
    def __init__(
        self,
        env,
        play: Callable,
        initialize: Callable[[Key, Timestep], tuple[PyTree, PyTree]],
        groups: int = 1,
        seat: Callable[[Array], Array] = first,
        join: Callable[[Array, Array], Array] = stack,
        temperature: float = 1.0,
        narrow: Callable[[Timestep], Timestep] | None = None,
    ):
        super().__init__(env)
        self._play = play
        self._initialize = initialize
        self._groups = groups
        self._seat = seat
        self._join = join
        self._temperature = temperature
        self._narrow = narrow

    @property
    def num_agents(self) -> int:
        return 1

    def narrow(self, joint: Timestep) -> Timestep:
        if self._narrow is not None:
            return self._narrow(joint)
        return joint.replace(
            action=self._seat(joint.action),
            reward=self._seat(joint.reward),
            terminated=self._seat(joint.terminated),
            truncated=self._seat(joint.truncated),
        )

    def init(self, key: Key) -> tuple[OpponentState, Timestep]:
        env_key, opponent_key = jax.random.split(key)
        env_state, joint = self._env.init(env_key)
        params, carry = self._initialize(opponent_key, joint)
        params = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (self._groups, *jnp.shape(leaf))), params
        )
        state = OpponentState(env_state, params=params, carry=carry, joint=joint)
        return state, self.narrow(joint)

    def step(
        self, key: Key, state: OpponentState, action: Array
    ) -> tuple[OpponentState, Timestep]:
        env_key, opponent_key = jax.random.split(key)
        carry, joint = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self._groups, *leaf.shape[1:]),
            (state.carry, state.joint),
        )
        carry, rival = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
            jax.vmap(self._play, in_axes=(1, 0, 1, 0, None), out_axes=1)(
                carry,
                state.params,
                joint,
                jax.random.split(opponent_key, self._groups),
                self._temperature,
            ),
        )
        env_state, joint = self._env.step(
            env_key, state.env_state, self._join(action, rival)
        )
        state = state.replace(env_state=env_state, carry=carry, joint=joint)
        return state, self.narrow(joint)

    def action_mask(self, state: OpponentState) -> Array | None:
        mask = self._env.action_mask(state.env_state)
        if mask is None:
            return None
        return self._seat(jnp.moveaxis(mask, -2, -1))

    def update(
        self, state: OpponentState, key: Key, opponents: PyTree = None, **kwargs
    ):
        if kwargs:
            state = state.replace(
                env_state=self._env.update(state.env_state, key, **kwargs)
            )
        if opponents is None:
            return state
        params = jax.tree.map(
            lambda old, new: jnp.asarray(new, old.dtype), state.params, opponents
        )
        _, carry = self._initialize(key, state.joint)
        return state.replace(params=params, carry=carry)
