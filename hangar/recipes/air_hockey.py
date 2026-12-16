"""What the black-box air hockey recipes share: the challenge's constants, raw actions, each seat's
centralized observation, and the challenge's hold agent as an opponent to rate against."""

import jax.numpy as jnp
import numpy as np

from boonta import Timestep
from boonta.environments.spaces import Space
from boonta.environments.wrappers.wrapper import Wrapper
from boonta.utils.typing import Key

# the challenge's observation of one seat, and how many steps the rules count penalties over
OBSERVATION = 23
BLOCK = 500
# where a seat's observation holds its joint positions
JOINTS = slice(6, 13)
# the rules' penalty for breaking joint position, joint velocity, end effector and link limits
PENALTY_WEIGHTS = (2.0, 1.0, 3.0, 3.0)


class RawActions(Wrapper):
    """Maps actions in [-1, 1] onto the declared bounds of the challenge's action space."""

    def __init__(self, env):
        super().__init__(env)
        space = env.action_space()
        self.low = jnp.asarray(space.low)
        self.high = jnp.asarray(space.high)

    def step(self, key, state, action):
        action = jnp.clip(action, -1.0, 1.0)
        command = self.low + 0.5 * (action + 1.0) * (self.high - self.low)
        return self._env.step(key, state, command)

    def action_space(self):
        space = self._env.action_space()
        return Space(
            shape=space.shape,
            dtype=space.dtype,
            low=-jnp.ones(space.shape, space.dtype),
            high=jnp.ones(space.shape, space.dtype),
        )


class Centralized(Wrapper):
    """Gives each seat its own observation, the other seat's observation and the referee's state.

    The actor reads only the first OBSERVATION entries. Under renewal the block progress and the
    violated flags are zeroed.
    """

    def __init__(self, env, renewal: bool):
        super().__init__(env)
        self.renewal = renewal

    def _observe(self, timestep):
        referee = timestep.info["privileged"][..., 17:]
        if self.renewal:
            referee = referee.at[..., 1:].set(0.0)
        return jnp.concatenate([timestep.obs, timestep.obs[:, ::-1], referee], axis=-1)

    def observation_space(self):
        space = self._env.observation_space()
        *seats, size = space.shape
        shape = (*seats, 2 * size + 6)
        return Space(
            shape=shape,
            dtype=space.dtype,
            low=np.full(shape, -np.inf, np.float32),
            high=np.full(shape, np.inf, np.float32),
        )

    def init(self, key):
        state, timestep = self._env.init(key)
        return state, timestep.replace(obs=self._observe(timestep))

    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        return state, timestep.replace(obs=self._observe(timestep))


class Hold:
    """The challenge's hold agent as an algorithm that only acts: every joint stays where it is.

    It acts through RawActions, so it commands its joints' current positions, mapped onto
    [-1, 1], at zero velocity.
    """

    def init(self, key: Key, timestep: Timestep) -> tuple[None, None]:
        return None, None

    def step(
        self, state, carry, key: Key, timestep: Timestep, temperature: float = 1.0
    ):
        from boonta.environments.air_hockey import _links

        _, _, (lower, upper, _) = _links()
        joints = timestep.obs[..., JOINTS]
        position = 2.0 * (joints - lower) / (upper - lower) - 1.0
        return (
            state,
            carry,
            jnp.concatenate([position, jnp.zeros_like(position)], -1),
            {},
        )
