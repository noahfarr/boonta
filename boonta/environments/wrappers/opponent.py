from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.environments.spaces import Space
from boonta.utils import Array, Key, PyTree, Timestep, join_seats, take_seat

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class OpponentState(WrapperState):
    params: PyTree = struct.field(metadata={"partition_spec": P()})
    carry: PyTree
    joint: Timestep


def distribution(output):
    return output[0] if isinstance(output, tuple) else output


def network_rival(network):
    def initialize(key: Key, view: Timestep) -> tuple[PyTree, PyTree]:
        return network.init(key, view.obs, temperature=1.0), None

    def play(carry, params, view, key, temperature):
        output = network.apply(params, view.obs, temperature=temperature)
        return carry, distribution(output).sample(seed=key)

    return play, initialize


def unseat(space: Space, seat: int = 0) -> Space:
    return jax.tree.map(
        lambda leaf: leaf.seat(seat),
        space,
        is_leaf=lambda leaf: isinstance(leaf, Space),
    )


class Opponent(Wrapper):
    def __init__(
        self,
        env,
        play: Callable,
        initialize: Callable[[Key, Timestep], tuple[PyTree, PyTree]],
        groups: int = 1,
        seat: int = 0,
        temperature: float = 1.0,
    ):
        assert env.num_agents == 2, (
            f"Opponent seats a learner against a rival, so it needs an environment with two agents, "
            f"not {env.num_agents}"
        )
        super().__init__(env)
        self._play = play
        self._initialize = initialize
        self._groups = groups
        self._seat = seat
        self._rival = 1 - seat
        self._temperature = temperature

    @property
    def num_agents(self) -> int:
        return 1

    def observation_space(self):
        return unseat(self._env.observation_space(), self._seat)

    def action_space(self):
        return unseat(self._env.action_space(), self._seat)

    def join(self, action: Array, rival: Array) -> Array:
        return join_seats(action, rival, self._seat)

    def init(self, key: Key) -> tuple[OpponentState, Timestep]:
        env_key, opponent_key = jax.random.split(key)
        env_state, joint = self._env.init(env_key)
        params, carry = self._initialize(opponent_key, joint.seat(self._rival))
        params = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (self._groups, *jnp.shape(leaf))), params
        )
        state = OpponentState(env_state, params=params, carry=carry, joint=joint)
        return state, joint.seat(self._seat)

    def step(
        self, key: Key, state: OpponentState, action: Array
    ) -> tuple[OpponentState, Timestep]:
        env_key, opponent_key = jax.random.split(key)
        carry, view = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self._groups, *leaf.shape[1:]),
            (state.carry, state.joint.seat(self._rival)),
        )
        carry, rival = jax.tree.map(
            lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
            jax.vmap(self._play, in_axes=(1, 0, 1, 0, None), out_axes=1)(
                carry,
                state.params,
                view,
                jax.random.split(opponent_key, self._groups),
                self._temperature,
            ),
        )
        env_state, joint = self._env.step(env_key, state.env_state, self.join(action, rival))
        state = state.replace(env_state=env_state, carry=carry, joint=joint)
        return state, joint.seat(self._seat)

    def observe(self, state: OpponentState) -> PyTree:
        return take_seat(self._env.observe(state.env_state), self._seat)

    def action_mask(self, state: OpponentState) -> Array | None:
        mask = self._env.action_mask(state.env_state)
        if mask is None:
            return None
        return take_seat(mask, self._seat)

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
        _, carry = self._initialize(key, state.joint.seat(self._rival))
        return state.replace(params=params, carry=carry)
