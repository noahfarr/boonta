import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import (ClipAction, NormalizeObservation,
                                          NormalizeReward,
                                          RecordEpisodeStatistics)
from boonta.networks import ActorCritic, FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity

from . import recipe
from . import schedules


def make(cfg):
    dtype = cfg.network.dtype
    env = environments.make(**cfg.environment)
    action_dim, *_ = env.action_space().shape
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=Identity()),
        head=ActorCritic(
            actor=Gaussian(
                nn.Sequential(
                    [nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(2 * action_dim, dtype=jnp.float32)]
                )
            ),
            critic=nn.Sequential([nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(1, dtype=jnp.float32)]),
        ),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(
                schedules.learning_rate(
                    cfg,
                    batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps,
                    passes=cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches,
                ),
                eps=cfg.optimizer.eps,
            ),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = NormalizeReward(NormalizeObservation(ClipAction(env)), gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    ["brax/mujoco", "mujoco_playground/dm_control_suite"],
    hyperparameters={
        "brax": {
            "num_steps": 50_000_000,
            "algorithm": {
                "gae_lambda": 0.95,
                "num_minibatches": 32,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "config": {
                    "num_steps": 16,
                },
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "mujoco_playground": {
            "num_steps": 60_000_000,
            "algorithm": {
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "num_minibatches": 32,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "config": {
                    "num_steps": 16,
                },
            },
            "environment": {
                "num_envs": 4096,
            },
        },
    },
)
