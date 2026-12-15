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
    weights: Array = struct.field(metadata={"partition_spec": P()})
    restarting: Array = struct.field(metadata={"partition_spec": P()})
    assigned: Array = struct.field(metadata={"partition_spec": P()})
    upcoming: Array
    playing: Array


def _tag_theta(timestep: Timestep, playing: Array) -> Timestep:
    return timestep.replace(info={**(timestep.info or {}), "theta": playing})


class UED(Wrapper):
    def init(self, key: Key) -> tuple[UEDState, Timestep]:
        env_state, timestep = self._env.init(key)
        playing = jnp.full(self.num_envs, -1, jnp.int32)
        state = UEDState(
            env_state,
            theta=None,
            weights=None,
            restarting=jnp.bool_(False),
            assigned=jnp.bool_(False),
            upcoming=playing,
            playing=playing,
        )
        return state, _tag_theta(timestep, playing)

    def start_theta(
        self, key: Key, state: UEDState, env_state, index: Array, chosen: Array
    ):
        theta = jax.tree.map(lambda leaf: leaf[jnp.maximum(index, 0)], state.theta)
        keys = jax.random.split(key, self.num_envs)
        started = jax.vmap(
            lambda inner, key, level: self._env.update(inner, key, theta=level)
        )(env_state, keys, theta)
        obs = self._env.observe(started)
        chosen = chosen & (index >= 0)

        def select(fresh, leaf):
            return jnp.where(broadcast(chosen, leaf), fresh, leaf)

        return jax.tree.map(select, started, env_state), chosen, obs

    def sample_theta(self, key: Key, state: UEDState, fallback: Array) -> Array:
        if state.weights is None:
            return fallback
        weighted = state.weights.sum() > 0
        num_slots, *_ = state.weights.shape
        sampled = jax.random.choice(
            key,
            num_slots,
            (self.num_envs,),
            p=jnp.where(weighted, state.weights, 1.0),
        ).astype(jnp.int32)
        return jnp.where(weighted, sampled, fallback)

    def reset_finished(
        self, key: Key, state: UEDState, env_state, timestep: Timestep, done: Array
    ):
        next_playing = self.sample_theta(
            jax.random.fold_in(key, 1), state, state.playing
        )
        env_state, chosen, obs = self.start_theta(
            key, state, env_state, next_playing, done
        )
        obs = jax.tree.map(
            lambda fresh, leaf: jnp.where(broadcast(chosen, leaf), fresh, leaf),
            obs,
            timestep.obs,
        )
        return (
            env_state,
            timestep.replace(obs=obs),
            jnp.where(chosen, next_playing, state.playing),
        )

    def restart_theta(
        self, key: Key, state: UEDState, env_state, timestep: Timestep, playing: Array
    ):
        drawn = self.sample_theta(key, state, jnp.full(self.num_envs, -1, jnp.int32))
        index = jnp.where(state.assigned, state.upcoming, drawn)
        env_state, chosen, obs = self.start_theta(
            jax.random.fold_in(key, 1),
            state,
            env_state,
            index,
            jnp.ones(self.num_envs, bool),
        )
        obs = jax.tree.map(
            lambda fresh, leaf: jnp.where(broadcast(chosen, leaf), fresh, leaf),
            obs,
            timestep.obs,
        )
        truncated = timestep.truncated | (
            broadcast(chosen, timestep.truncated) & ~timestep.terminated
        )
        timestep = timestep.replace(obs=obs, truncated=truncated)
        return env_state, timestep, jnp.where(chosen, index, playing)

    def step(
        self, key: Key, state: UEDState, action: Array
    ) -> tuple[UEDState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        playing = state.playing
        if state.theta is not None:
            done = timestep.done.reshape(self.num_envs, -1).all(axis=-1)
            env_state, timestep, playing = jax.lax.cond(
                jnp.any(done & (playing >= 0)),
                lambda: self.reset_finished(
                    jax.random.fold_in(key, 2), state, env_state, timestep, done
                ),
                lambda: (env_state, timestep, playing),
            )
            env_state, timestep, playing = jax.lax.cond(
                state.restarting,
                lambda: self.restart_theta(
                    jax.random.fold_in(key, 1), state, env_state, timestep, playing
                ),
                lambda: (env_state, timestep, playing),
            )
        timestep = _tag_theta(timestep, state.playing)
        state = state.replace(
            env_state=env_state,
            playing=playing,
            restarting=jnp.bool_(False),
            assigned=jnp.bool_(False),
        )
        return state, timestep

    def update(
        self,
        state: UEDState,
        key: Key,
        theta: PyTree = None,
        weights: Array = None,
        restart: bool | Array = False,
        assign: Array = None,
        **kwargs,
    ) -> UEDState:
        if kwargs:
            state = state.replace(
                env_state=self._env.update(state.env_state, key, **kwargs)
            )
        if theta is not None:
            state = state.replace(theta=theta)
        if weights is not None:
            state = state.replace(weights=jnp.asarray(weights, jnp.float32))
        if restart is not False:
            restarting = jnp.asarray(restart, bool)
            state = state.replace(
                restarting=state.restarting | restarting,
                assigned=jnp.where(restarting, jnp.bool_(False), state.assigned),
            )
        if assign is not None:
            state = state.replace(
                restarting=jnp.bool_(True),
                assigned=jnp.bool_(True),
                upcoming=jnp.asarray(assign, jnp.int32),
            )
        if state.theta is not None and state.weights is not None:
            num_slots, *_ = state.weights.shape
            for leaf in jax.tree.leaves(state.theta):
                leaf_slots, *_ = leaf.shape
                assert leaf_slots == num_slots, (
                    "theta and weights must hold one entry per slot"
                )
        return state
