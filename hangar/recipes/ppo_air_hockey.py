import flax.linen as nn
import jax.numpy as jnp
import optax
from flax import struct
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.spaces import Space
from boonta.environments.wrappers import (NormalizeObservation,
                                          RecordMultiAgentEpisodeStatistics)
from boonta.environments.wrappers.wrapper import Wrapper, WrapperState
from boonta.networks import ActorCritic, FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity

JOINTS = slice(6, 13)


@struct.dataclass
class RelativeState(WrapperState):
    position: jnp.ndarray


class Relative(Wrapper):
    def __init__(self, env, step_size: float = 0.05):
        super().__init__(env)
        self.step_size = step_size

    def init(self, key):
        env_state, timestep = self._env.init(key)
        return RelativeState(env_state, timestep.obs[..., JOINTS]), timestep

    def step(self, key, state, action):
        space = self._env.action_space()
        offset, speed = jnp.split(jnp.clip(action, -1.0, 1.0), 2, axis=-1)
        _, velocity_limit = jnp.split(jnp.asarray(space.high), 2, axis=-1)
        command = jnp.concatenate(
            [state.position + self.step_size * offset, speed * velocity_limit], axis=-1
        )
        env_state, timestep = self._env.step(key, state.env_state, command)
        state = RelativeState(env_state, timestep.obs[..., JOINTS])
        return state, timestep.replace(action=action)

    def action_space(self):
        space = self._env.action_space()
        return Space(
            shape=space.shape,
            dtype=space.dtype,
            low=-jnp.ones(space.shape, space.dtype),
            high=jnp.ones(space.shape, space.dtype),
        )


def tower():
    return nn.Sequential([nn.Dense(512), nn.elu, nn.Dense(256), nn.elu, nn.Dense(128), nn.elu])


def make(cfg):
    env = environments.make(**cfg.environment)
    _, action_dim = env.action_space().shape

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=Identity()),
        head=ActorCritic(
            actor=Gaussian(nn.Sequential([tower(), nn.Dense(2 * action_dim)])),
            critic=nn.Sequential([tower(), nn.Dense(1)]),
        ),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(cfg.optimizer.lr),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = Relative(env)
    env = NormalizeObservation(env)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
