import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import (
    NormalizeReward,
    RecordEpisodeStatistics,
)
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity, Parameter, RunningNorm

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    actor_learning_rate: float = 0.0003,
    critic_learning_rate: float = 0.0003,
    alpha_learning_rate: float = 0.0003,
    lagrangian_learning_rate: float = 0.0003,
    features: int = 512,
    actor_layers: int = 3,
    critic_layers: int = 4,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    env = instantiate(environment.auto_reset, env)

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    RunningNorm(),
                    *[
                        module
                        for _ in range(actor_layers)
                        for module in (
                            nn.Dense(features, dtype=dtype, param_dtype=param_dtype),
                            nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                            nn.swish,
                        )
                    ],
                ]
            ),
        ),
        head=SquashedGaussian(
            nn.Dense(2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=RunningNorm(),
            action_extractor=Identity(),
        ),
        head=nn.Sequential(
            [
                *[
                    module
                    for _ in range(critic_layers)
                    for module in (
                        nn.Dense(features, dtype=dtype, param_dtype=param_dtype),
                        nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                        nn.swish,
                    )
                ],
                nn.Dense(
                    algorithm.num_bins, dtype=jnp.float32, param_dtype=param_dtype
                ),
            ]
        ),
    )

    agent = instantiate(algorithm, action_dim=action_dim)(
        actor=actor,
        critic=critic,
        alpha=Parameter(),
        lagrangian=Parameter(),
        actor_optimizer=optax.adam(actor_learning_rate),
        critic_optimizer=optax.adam(critic_learning_rate),
        alpha_optimizer=optax.adam(alpha_learning_rate),
        lagrangian_optimizer=optax.adam(lagrangian_learning_rate),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = NormalizeReward(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "reppo",
    "brax/mujoco",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 256,
            "max": 8192,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 8,
            "max": 128,
            "center": "${podracer.rollout_length}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 256,
            "center": "${algorithm.num_minibatches}",
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 8,
            "center": "${algorithm.update_epochs}",
        },
        "recipe.features": {
            "distribution": "uniform_pow2",
            "min": 128,
            "max": 1024,
            "center": "${recipe.features}",
        },
        "recipe.actor_layers": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 4,
            "center": "${recipe.actor_layers}",
        },
        "recipe.critic_layers": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 5,
            "center": "${recipe.critic_layers}",
        },
        "recipe.actor_learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 3e-3,
            "center": "${recipe.actor_learning_rate}",
        },
        "recipe.critic_learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 3e-3,
            "center": "${recipe.critic_learning_rate}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.95,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.td_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.99,
            "center": "${algorithm.td_lambda}",
        },
        "algorithm.target_kl": {
            "distribution": "log_normal",
            "min": 0.01,
            "max": 1.0,
            "center": "${algorithm.target_kl}",
        },
        "algorithm.target_entropy_scale": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 2.0,
            "center": "${algorithm.target_entropy_scale}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 1024,
            },
        },
        "brax": {
            "num_steps": 50_000_000,
            "podracer": {
                "rollout_length": 32,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "brax/mujoco/ant": {
            "num_steps": 50_800_000,
            "environment": {
                "num_envs": 8192,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "algorithm": {
                "num_minibatches": 64,
                "update_epochs": 6,
                "gamma": 0.976,
                "td_lambda": 0.983,
                "target_kl": 0.0608,
                "target_entropy_scale": 0.788,
            },
            "recipe": {
                "features": 1024,
                "actor_layers": 1,
                "critic_layers": 4,
                "actor_learning_rate": 0.000327,
                "critic_learning_rate": 0.000223,
            },
        },
    },
)
