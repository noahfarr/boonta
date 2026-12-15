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
        info = {**(timestep.info or {}), "theta": level_indices}
        return state, timestep.replace(info=info)

    def step(
        self, key: Key, state: UEDState, action: Array
    ) -> tuple[UEDState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        level_indices = state.level_indices
        if state.theta is not None:
            done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
            interrupted = ~done & (state.restart_mask | (state.level_indices < 0))
            load_mask = done | interrupted
            next_indices = jax.random.categorical(
                jax.random.fold_in(key, 1), jnp.log(state.weights)
            ).astype(jnp.int32)

            def load_levels(env_state, obs):
                next_levels = jax.tree.map(lambda leaf: leaf[next_indices], state.theta)
                keys = jax.random.split(jax.random.fold_in(key, 2), self.num_envs)
                loaded_states = jax.vmap(
                    lambda inner, key, level: self._env.update(inner, key, theta=level)
                )(env_state, keys, next_levels)

                def select(fresh, leaf):
                    return jnp.where(broadcast(load_mask, leaf), fresh, leaf)

                return (
                    jax.tree.map(select, loaded_states, env_state),
                    jax.tree.map(select, self._env.observe(loaded_states), obs),
                )

            env_state, obs = jax.lax.cond(
                load_mask.any(),
                load_levels,
                lambda *args: args,
                env_state,
                timestep.obs,
            )
            truncated = timestep.truncated | (
                broadcast(interrupted, timestep.truncated) & ~timestep.terminated
            )
            timestep = timestep.replace(obs=obs, truncated=truncated)
            level_indices = jnp.where(load_mask, next_indices, level_indices)
        info = {**(timestep.info or {}), "theta": state.level_indices}
        state = state.replace(
            env_state=env_state,
            restart_mask=jnp.zeros(self.num_envs, bool),
            level_indices=level_indices,
        )
        return state, timestep.replace(info=info)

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
