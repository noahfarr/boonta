import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.algorithms.wrappers import RND
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe
from . import schedules


def observation_extractor():
    return nn.Sequential(
        [
            lambda obs: obs.astype(jnp.float32),
            nn.Conv(16, (3, 3), padding="VALID"),
            nn.relu,
            Flatten(start_dim=-3),
            nn.Dense(128),
            nn.relu,
        ]
    )


def curiosity_network(head):
    return Network(
        feature_extractor=FeatureExtractor(observation_extractor=observation_extractor()),
        head=head,
    )


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    dtype = cfg.network.dtype
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [lambda obs: obs.astype(jnp.float32), Flatten(start_dim=-3)]
            ),
        ),
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [nn.Dense(64, dtype=dtype), nn.relu, nn.Dense(64, dtype=dtype), nn.relu, nn.Dense(num_actions, dtype=jnp.float32)]
                )
            ),
            critic=nn.Sequential([nn.Dense(64, dtype=dtype), nn.relu, nn.Dense(64, dtype=dtype), nn.relu, nn.Dense(1, dtype=jnp.float32)]),
        ),
    )

    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps,
        passes=cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches,
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(learning_rate, eps=cfg.optimizer.eps),
        ),
    )

    if cfg.intrinsic_reward:
        intrinsic_reward = instantiate(cfg.intrinsic_reward)
        if intrinsic_reward.func is RND:
            algorithm = intrinsic_reward(
                algorithm=algorithm,
                random_network=curiosity_network(nn.Dense(64)),
                predictor_network=curiosity_network(
                    nn.Sequential([nn.Dense(128), nn.relu, nn.Dense(128), nn.relu, nn.Dense(64)])
                ),
                critic_network=curiosity_network(nn.Dense(1)),
            )
        else:
            raise ValueError(
                f"the PPO MinAtar recipe builds networks for RND, not {intrinsic_reward.func.__name__}"
            )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "gymnax/minatar",
    groups={
        "intrinsic_reward": None,
    },
    search_space="ppo/gymnax/minatar",
    hyperparameters={
        "gymnax/minatar": {
            "num_steps": 20_000_000,
        },
    },
)
