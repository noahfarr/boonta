import jax.numpy as jnp
import lox
from flax import struct

from boonta import Timestep
from boonta.utils import Array, Key

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class RecordEpisodeStatisticsState(WrapperState):
    episode_returns: Array
    discounted_episode_returns: Array
    episode_discount: Array
    episode_lengths: Array


class RecordEpisodeStatistics(Wrapper):
    def __init__(self, env, gamma: float = 0.99):
        super().__init__(env)
        self._gamma = gamma

    def init(
        self, key: Key
    ) -> tuple[RecordEpisodeStatisticsState, Timestep]:
        env_state, timestep = self._env.init(key)
        returns = jnp.zeros_like(timestep.reward)
        batch_shape = (
            timestep.reward.shape[:-1]
            if self._env.num_agents > 1
            else timestep.reward.shape
        )
        state = RecordEpisodeStatisticsState(
            env_state,
            returns,
            returns,
            jnp.ones(batch_shape, returns.dtype),
            jnp.zeros(batch_shape, jnp.int32),
        )
        return state, timestep

    def step(
        self,
        key: Key,
        state: RecordEpisodeStatisticsState,
        action: Array,
    ) -> tuple[RecordEpisodeStatisticsState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        multi_agent = self._env.num_agents > 1
        done = timestep.done.all(axis=-1) if multi_agent else timestep.done
        discount = (
            state.episode_discount[..., None]
            if multi_agent
            else state.episode_discount
        )
        done_mask = done[..., None] if multi_agent else done

        new_episode_return = state.episode_returns + timestep.reward
        new_discounted_episode_return = (
            state.discounted_episode_returns + discount * timestep.reward
        )
        new_episode_discount = state.episode_discount * self._gamma
        new_episode_length = state.episode_lengths + 1
        state = RecordEpisodeStatisticsState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done_mask),
            discounted_episode_returns=new_discounted_episode_return
            * (1 - done_mask),
            episode_discount=new_episode_discount * (1 - done) + done,
            episode_lengths=new_episode_length * (1 - done),
        )
        mean_return = (
            new_episode_return.mean(axis=-1)
            if multi_agent
            else new_episode_return
        )
        mean_discounted = (
            new_discounted_episode_return.mean(axis=-1)
            if multi_agent
            else new_discounted_episode_return
        )
        logs = {
            "episode_statistics/episode_return": jnp.where(
                done, mean_return, jnp.nan
            ),
            "episode_statistics/discounted_episode_return": jnp.where(
                done, mean_discounted, jnp.nan
            ),
            "episode_statistics/episode_length": jnp.where(
                done, new_episode_length, jnp.nan
            ),
        }
        if multi_agent:
            for agent in range(self._env.num_agents):
                logs[f"episode_statistics/agent_{agent}/episode_return"] = jnp.where(
                    done, new_episode_return[..., agent], jnp.nan
                )
                logs[
                    f"episode_statistics/agent_{agent}/discounted_episode_return"
                ] = jnp.where(
                    done, new_discounted_episode_return[..., agent], jnp.nan
                )
        lox.log(logs)
        return state, timestep
