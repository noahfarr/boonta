import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import LogInfo, RecordMultiAgentEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import schedules


class GridProprioEncoder(nn.Module):
    features: int

    @nn.compact
    def __call__(self, obs):
        grid = obs["grid"].astype(jnp.float32)
        proprio = obs["proprio"].astype(jnp.float32)
        batch_shape = grid.shape[:-3]

        x = grid.reshape((-1, *grid.shape[-3:]))
        x = nn.Conv(16, (3, 3), strides=(2, 2), padding="VALID")(x)
        x = nn.relu(x)
        x = x.reshape((*batch_shape, -1))

        x = jnp.concatenate([x, proprio], axis=-1)
        x = nn.Dense(self.features)(x)
        return nn.relu(x)


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    num_agents = env.num_agents
    _, sample_ts = jax.eval_shape(env.init, jax.random.key(0))
    info_keys = tuple(cfg.environment.get("info_keys", tuple(sample_ts.info.keys())))
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=GridProprioEncoder(cfg.cell.features),
        ),
        torso=instantiate(cfg.stack),
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions)),
            critic=nn.Dense(1),
        ),
    )
    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps * num_agents,
    )
    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    if info_keys:
        env = LogInfo(env, keys=info_keys, tags=())
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
