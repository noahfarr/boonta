import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep
from boonta.utils import Array, Key, PyTree, broadcast

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class UEDState(WrapperState):
    theta: PyTree = struct.field(metadata={"partition_spec": P()})
    weights: Array
    restart_mask: Array
    level_indices: Array


def _tag_theta(timestep: Timestep, level_indices: Array) -> Timestep:
    return timestep.replace(info={**(timestep.info or {}), "theta": level_indices})


class UED(Wrapper):
    def init(self, key: Key) -> tuple[UEDState, Timestep]:
        env_state, timestep = self._env.init(key)
        level_indices = jnp.full(self.num_envs, -1, jnp.int32)
        state = UEDState(
            env_state,
            theta=None,
            weights=None,
            restart_mask=jnp.zeros(self.num_envs, bool),
            level_indices=level_indices,
        )
        return state, _tag_theta(timestep, level_indices)

    def step(
        self, key: Key, state: UEDState, action: Array
    ) -> tuple[UEDState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        if state.theta is None:
            state = state.replace(
                env_state=env_state, restart_mask=jnp.zeros(self.num_envs, bool)
            )
            return state, _tag_theta(timestep, state.level_indices)
        done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
        cut = ~done & (state.restart_mask | (state.level_indices < 0))
        starting = done | cut
        drawn = jax.random.categorical(
            jax.random.fold_in(key, 1), jnp.log(state.weights)
        ).astype(jnp.int32)

        def start(env_state, obs):
            theta = jax.tree.map(lambda leaf: leaf[drawn], state.theta)
            keys = jax.random.split(jax.random.fold_in(key, 2), self.num_envs)
            started = jax.vmap(
                lambda inner, key, level: self._env.update(inner, key, theta=level)
            )(env_state, keys, theta)

            def select(fresh, leaf):
                return jnp.where(broadcast(starting, leaf), fresh, leaf)

            return (
                jax.tree.map(select, started, env_state),
                jax.tree.map(select, self._env.observe(started), obs),
            )

        env_state, obs = jax.lax.cond(
            starting.any(), start, lambda *args: args, env_state, timestep.obs
        )
        truncated = timestep.truncated | (
            broadcast(cut, timestep.truncated) & ~timestep.terminated
        )
        timestep = _tag_theta(
            timestep.replace(obs=obs, truncated=truncated), state.level_indices
        )
        state = state.replace(
            env_state=env_state,
            restart_mask=jnp.zeros(self.num_envs, bool),
            level_indices=jnp.where(starting, drawn, state.level_indices),
        )
        return state, timestep

    def update(
        self,
        state: UEDState,
        key: Key,
        theta: PyTree = None,
        weights: Array = None,
        restart: Array = None,
        **kwargs,
    ) -> UEDState:
        if kwargs:
            state = state.replace(
                env_state=self._env.update(state.env_state, key, **kwargs)
            )
        if theta is not None:
            assert weights is not None, "Expected weights alongside theta."
            num_levels, *_ = jax.tree.leaves(theta)[0].shape
            state = state.replace(
                theta=theta,
                weights=jnp.broadcast_to(
                    jnp.asarray(weights, jnp.float32), (self.num_envs, num_levels)
                ),
            )
        if restart is not None:
            state = state.replace(
                restart_mask=state.restart_mask | jnp.asarray(restart, bool)
            )
        return state
