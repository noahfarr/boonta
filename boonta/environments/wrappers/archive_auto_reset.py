import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.utils import Array, Key, PyTree, Timestep, broadcast

from .vectorize import Vectorize
from .wrapper import WrapperState


@struct.dataclass
class ArchiveAutoResetState(WrapperState):
    env_states: PyTree = struct.field(metadata={"partition_spec": P()})
    observations: PyTree = struct.field(metadata={"partition_spec": P()})
    times: Array = struct.field(metadata={"partition_spec": P()})
    cursor: Array = struct.field(metadata={"partition_spec": P()})
    weights: Array = struct.field(metadata={"partition_spec": P()})
    restarting: Array = struct.field(metadata={"partition_spec": P()})
    time: Array
    slot: Array
    episode_returns: Array
    rho_mask: Array


class ArchiveAutoReset(Vectorize):

    def __init__(self, env, num_envs: int, capacity: int, stride: int):
        super().__init__(env, num_envs=num_envs)
        assert capacity >= num_envs, "one step can write every env, so the ring must hold them all"
        self.capacity = capacity
        self.stride = stride

    def init(self, key: Key) -> tuple[ArchiveAutoResetState, Timestep]:
        env_state, timestep = super().init(key)

        def ring(leaf):
            return jnp.zeros((self.capacity, *leaf.shape[1:]), leaf.dtype)

        state = ArchiveAutoResetState(
            env_state,
            env_states=jax.tree.map(ring, env_state),
            observations=jax.tree.map(ring, timestep.obs),
            times=jnp.full(self.capacity, -1, jnp.int32),
            cursor=jnp.int32(0),
            weights=jnp.zeros(self.capacity, jnp.float32),
            restarting=jnp.bool_(False),
            time=jnp.zeros(self.num_envs, jnp.int32),
            slot=jnp.full(self.num_envs, -1, jnp.int32),
            episode_returns=jnp.zeros(self.num_envs, jnp.float32),
            rho_mask=jnp.ones(self.num_envs, bool),
        )
        return self.record(state, timestep.obs), self.tag(timestep, state)

    def tag(self, timestep: Timestep, state: ArchiveAutoResetState) -> Timestep:
        return timestep.replace(info={**(timestep.info or {}), "time": state.time, "slot": state.slot})

    def record(self, state: ArchiveAutoResetState, obs: PyTree) -> ArchiveAutoResetState:
        due = (state.time + jnp.arange(self.num_envs)) % self.stride == 0
        slots = jnp.where(due, (state.cursor + jnp.cumsum(due) - 1) % self.capacity, self.capacity)

        def write(held, leaf):
            return held.at[slots].set(leaf, mode="drop")

        return state.replace(
            env_states=jax.tree.map(write, state.env_states, state.env_state),
            observations=jax.tree.map(write, state.observations, obs),
            times=state.times.at[slots].set(state.time, mode="drop"),
            cursor=(state.cursor + due.sum()) % self.capacity,
        )

    def step(self, key: Key, state: ArchiveAutoResetState, action: Array):
        step_key, reset_key, slot_key = jax.random.split(key, 3)
        env_state, timestep = super().step(step_key, state.env_state, action)
        initial_state, initial_timestep = super().init(reset_key)
        done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
        episode_returns = state.episode_returns + timestep.reward.reshape(self.num_envs, -1).sum(axis=-1)
        lox.log(
            {"episode_statistics/rho_return": jnp.where(done & state.rho_mask, episode_returns, jnp.nan)}
        )

        def select(mask, new, old):
            return jax.tree.map(lambda new, old: jnp.where(broadcast(mask, old), new, old), new, old)

        obs = select(done, initial_timestep.obs, timestep.obs)
        state = self.record(
            state.replace(
                env_state=select(done, initial_state, env_state),
                time=jnp.where(done, 0, state.time + 1),
                slot=jnp.where(done, -1, state.slot),
                episode_returns=jnp.where(done, 0.0, episode_returns),
            ),
            obs,
        )

        stocked = (state.weights * (state.times >= 0)).sum() > 0
        drawn = jax.random.choice(
            slot_key, self.capacity, (self.num_envs,), p=jnp.where(stocked, state.weights, 1.0)
        ).astype(jnp.int32)
        cut = ~state.rho_mask & stocked & (done | state.restarting) & (state.times[drawn] >= 0)
        obs = select(cut, jax.tree.map(lambda leaf: leaf[drawn], state.observations), obs)
        state = state.replace(
            env_state=select(cut, jax.tree.map(lambda leaf: leaf[drawn], state.env_states), state.env_state),
            time=jnp.where(cut, state.times[drawn], state.time),
            slot=jnp.where(cut, drawn, state.slot),
            episode_returns=jnp.where(cut, 0.0, state.episode_returns),
            restarting=jnp.bool_(False),
        )
        truncated = timestep.truncated | (broadcast(cut, timestep.truncated) & ~timestep.terminated)
        timestep = timestep.replace(obs=obs, truncated=truncated)
        return state, self.tag(timestep, state)

    def update(
        self,
        state: ArchiveAutoResetState,
        key: Key,
        weights: Array | None = None,
        rho_mask: Array | None = None,
        **kwargs,
    ):
        if kwargs:
            state = state.replace(env_state=self._env.update(state.env_state, key, **kwargs))
        if weights is not None:
            state = state.replace(weights=weights, rho_mask=rho_mask, restarting=jnp.bool_(True))
        return state

    def observe(self, state: ArchiveAutoResetState) -> PyTree:
        return super().observe(state.env_state)

    def action_mask(self, state: ArchiveAutoResetState) -> Array | None:
        return super().action_mask(state.env_state)
