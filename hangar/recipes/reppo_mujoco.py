import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import (NormalizeObservation,
                                          NormalizeReward,
                                          RecordEpisodeStatistics)
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity, Parameter

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype, param_dtype,
    actor_learning_rate: float = 0.0003,
    critic_learning_rate: float = 0.0003,
    alpha_learning_rate: float = 0.0003,
    lagrangian_learning_rate: float = 0.0003,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    env = instantiate(environment.auto_reset, env)

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.swish,
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.swish,
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.swish,
                ]
            ),
        ),
        head=SquashedGaussian(nn.Dense(2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype)),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(),
            action_extractor=Identity(),
        ),
        head=nn.Sequential(
            [
                nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(algorithm.num_bins, dtype=jnp.float32, param_dtype=param_dtype),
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

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = NormalizeObservation(env)
    env = NormalizeReward(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "reppo",
    "brax/mujoco",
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
    },
)
