import jax
import jax.numpy as jnp
import lox
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.utils import Array, Key, PyTree, Timestep, broadcast

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class StateBufferState(WrapperState):
    snapshots: PyTree = struct.field(metadata={"partition_spec": P()})
    observations: PyTree = struct.field(metadata={"partition_spec": P()})
    depths: Array = struct.field(metadata={"partition_spec": P()})
    cursor: Array = struct.field(metadata={"partition_spec": P()})
    depth: Array
    returns: Array


def _tag_depth(timestep: Timestep, depth: Array) -> Timestep:
    return timestep.replace(info={**(timestep.info or {}), "depth": depth})


class StateBuffer(Wrapper):
    """A ring of environment states, each stored with its observation and its episode step.

    Every env writes its state every `stride` steps. The first `num_restored` envs are the ones a
    pit restores from the ring; the rest only play episodes from the start distribution, and their
    returns are logged as `episode_statistics/rho_return`.
    """

    def __init__(self, env, capacity: int, stride: int, num_restored: int):
        super().__init__(env)
        assert capacity >= env.num_envs, "one step can write every env, so the ring must hold them all"
        assert 0 <= num_restored < env.num_envs, "at least one env must play from the start distribution"
        self.capacity = capacity
        self.stride = stride
        self.num_restored = num_restored

    def init(self, key: Key) -> tuple[StateBufferState, Timestep]:
        env_state, timestep = self._env.init(key)
        depth = jnp.zeros(self.num_envs, jnp.int32)

        def ring(leaf):
            return jnp.zeros((self.capacity, *leaf.shape[1:]), leaf.dtype)

        state = StateBufferState(
            env_state,
            snapshots=jax.tree.map(ring, env_state),
            observations=jax.tree.map(ring, timestep.obs),
            depths=jnp.full(self.capacity, -1, jnp.int32),
            cursor=jnp.int32(0),
            depth=depth,
            returns=jnp.zeros(self.num_envs, jnp.float32),
        )
        return self.record(state, timestep.obs), _tag_depth(timestep, depth)

    def record(self, state: StateBufferState, obs: PyTree) -> StateBufferState:
        due = (state.depth + jnp.arange(self.num_envs)) % self.stride == 0
        slots = jnp.where(due, (state.cursor + jnp.cumsum(due) - 1) % self.capacity, self.capacity)

        def write(held, leaf):
            return held.at[slots].set(leaf, mode="drop")

        return state.replace(
            snapshots=jax.tree.map(write, state.snapshots, state.env_state),
            observations=jax.tree.map(write, state.observations, obs),
            depths=state.depths.at[slots].set(state.depth, mode="drop"),
            cursor=(state.cursor + due.sum()) % self.capacity,
        )

    def step(self, key: Key, state: StateBufferState, action: Array) -> tuple[StateBufferState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
        returns = state.returns + timestep.reward.reshape(self.num_envs, -1).sum(axis=-1)
        from_start = jnp.arange(self.num_envs) >= self.num_restored
        lox.log(
            {
                "episode_statistics/rho_return": jnp.where(
                    done & from_start, returns, jnp.nan
                ),
            }
        )
        depth = jnp.where(done, 0, state.depth + 1)
        state = self.record(
            state.replace(
                env_state=env_state,
                depth=depth,
                returns=jnp.where(done, 0.0, returns),
            ),
            timestep.obs,
        )
        return state, _tag_depth(timestep, depth)

    def restore(
        self, state: StateBufferState, slots: Array, obs: PyTree
    ) -> tuple[StateBufferState, PyTree]:
        chosen = jnp.full(self.num_envs, -1, jnp.int32).at[: self.num_restored].set(slots)
        restored = (chosen >= 0) & (state.depths[jnp.maximum(chosen, 0)] >= 0)

        def pick(stored, held):
            new = stored[jnp.maximum(chosen, 0)]
            return jnp.where(broadcast(restored, held), new, held)

        state = state.replace(
            env_state=jax.tree.map(pick, state.snapshots, state.env_state),
            depth=jnp.where(restored, state.depths[jnp.maximum(chosen, 0)], state.depth),
            returns=jnp.where(restored, 0.0, state.returns),
        )
        return state, jax.tree.map(pick, state.observations, obs)
