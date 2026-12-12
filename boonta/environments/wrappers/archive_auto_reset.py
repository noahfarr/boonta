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
    time: Array
    episode_returns: Array
    restarted: Array
    upcoming_slots: Array


class ArchiveAutoReset(Vectorize):
    """Resets finished episodes to the start distribution and keeps an archive of the states its
    envs pass through.

    Every env writes its state, observation and episode step to a ring every `stride` steps.
    `update(state, key, slots=...)` cuts the envs given a slot into that stored state at the next
    step, as an auto reset into the archive. Envs that are never given a slot only play from the
    start distribution, and their returns are logged as `episode_statistics/rho_return`.
    """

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
            time=jnp.zeros(self.num_envs, jnp.int32),
            episode_returns=jnp.zeros(self.num_envs, jnp.float32),
            restarted=jnp.zeros(self.num_envs, bool),
            upcoming_slots=jnp.full(self.num_envs, -1, jnp.int32),
        )
        return self.record(state, timestep.obs), self.tag(timestep, state.time)

    def tag(self, timestep: Timestep, time: Array) -> Timestep:
        return timestep.replace(info={**(timestep.info or {}), "time": time})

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
        step_key, reset_key = jax.random.split(key)
        env_state, timestep = super().step(step_key, state.env_state, action)
        fresh, initial = super().init(reset_key)
        done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
        episode_returns = state.episode_returns + timestep.reward.reshape(self.num_envs, -1).sum(axis=-1)
        lox.log(
            {"episode_statistics/rho_return": jnp.where(done & ~state.restarted, episode_returns, jnp.nan)}
        )

        def select(mask, new, old):
            return jax.tree.map(lambda new, old: jnp.where(broadcast(mask, old), new, old), new, old)

        obs = select(done, initial.obs, timestep.obs)
        state = self.record(
            state.replace(
                env_state=select(done, fresh, env_state),
                time=jnp.where(done, 0, state.time + 1),
                episode_returns=jnp.where(done, 0.0, episode_returns),
            ),
            obs,
        )

        chosen = jnp.maximum(state.upcoming_slots, 0)
        cut = (state.upcoming_slots >= 0) & (state.times[chosen] >= 0)
        stored = jax.tree.map(lambda leaf: leaf[chosen], state.env_states)
        obs = select(cut, jax.tree.map(lambda leaf: leaf[chosen], state.observations), obs)
        state = state.replace(
            env_state=select(cut, stored, state.env_state),
            time=jnp.where(cut, state.times[chosen], state.time),
            episode_returns=jnp.where(cut, 0.0, state.episode_returns),
            upcoming_slots=jnp.full(self.num_envs, -1, jnp.int32),
        )
        truncated = timestep.truncated | (broadcast(cut, timestep.truncated) & ~timestep.terminated)
        timestep = timestep.replace(obs=obs, truncated=truncated)
        return state, self.tag(timestep, state.time)

    def update(self, state: ArchiveAutoResetState, key: Key, slots: Array | None = None, **kwargs):
        if kwargs:
            state = state.replace(env_state=self._env.update(state.env_state, key, **kwargs))
        if slots is not None:
            state = state.replace(upcoming_slots=slots, restarted=state.restarted | (slots >= 0))
        return state

    def observe(self, state: ArchiveAutoResetState) -> PyTree:
        return super().observe(state.env_state)

    def action_mask(self, state: ArchiveAutoResetState) -> Array | None:
        return super().action_mask(state.env_state)
