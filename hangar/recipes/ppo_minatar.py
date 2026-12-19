import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.wrappers import RND
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe


def observation_extractor(dtype=None, param_dtype=jnp.float32):
    return nn.Sequential(
        [
            lambda obs: obs.astype(dtype or jnp.float32),
            nn.Conv(16, (3, 3), padding="VALID", dtype=dtype, param_dtype=param_dtype),
            nn.relu,
            Flatten(start_dim=-3),
            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
            nn.relu,
        ]
    )


def curiosity_network(head, dtype=None, param_dtype=jnp.float32):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=observation_extractor(dtype, param_dtype)
        ),
        head=head,
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    intrinsic_reward,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
    features: int = 64,
    layers: int = 2,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [lambda obs: obs.astype(dtype or jnp.float32), Flatten(start_dim=-3)]
            ),
        ),
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        *[
                            module
                            for _ in range(layers)
                            for module in (
                                nn.Dense(
                                    features, dtype=dtype, param_dtype=param_dtype
                                ),
                                nn.relu,
                            )
                        ],
                        nn.Dense(
                            num_actions, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    *[
                        module
                        for _ in range(layers)
                        for module in (
                            nn.Dense(features, dtype=dtype, param_dtype=param_dtype),
                            nn.relu,
                        )
                    ],
                    nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                ]
            ),
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    if intrinsic_reward:
        intrinsic_reward = instantiate(intrinsic_reward)
        if intrinsic_reward.func is RND:
            agent = intrinsic_reward(
                algorithm=agent,
                random_network=curiosity_network(
                    nn.Dense(64, dtype=jnp.float32, param_dtype=param_dtype),
                    dtype,
                    param_dtype,
                ),
                predictor_network=curiosity_network(
                    nn.Sequential(
                        [
                            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                            nn.relu,
                            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                            nn.relu,
                            nn.Dense(64, dtype=jnp.float32, param_dtype=param_dtype),
                        ]
                    ),
                    dtype,
                    param_dtype,
                ),
                critic_network=curiosity_network(
                    nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                    dtype,
                    param_dtype,
                ),
                optimizer=optax.adam(1e-4),
            )
        else:
            raise ValueError(
                f"The PPO MinAtar recipe builds networks for RND, not {intrinsic_reward.func.__name__}."
            )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "ppo",
    ["gymnax/minatar", "gymnasium/minatar"],
    groups={
        "intrinsic_reward": "none",
    },
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 1_000_000,
            "max": 10_000_000,
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 256,
            "max": 4096,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 4,
            "max": 64,
            "center": "${podracer.rollout_length}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 64,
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
            "min": 32,
            "max": 512,
            "center": "${recipe.features}",
        },
        "recipe.layers": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 4,
            "center": "${recipe.layers}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 1e-2,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.gae_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.99,
            "center": "${algorithm.gae_lambda}",
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-4,
            "max": 0.3,
            "center": "${algorithm.entropy_coefficient}",
        },
        "algorithm.value_coefficient": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 5.0,
            "center": "${algorithm.value_coefficient}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "gymnax/minatar": {
            "num_steps": 20_000_000,
        },
        "gymnasium/minatar": {
            "search_space": {
                "num_steps": {
                    "distribution": "log_normal",
                    "min": 50_000,
                    "max": 1_000_000,
                },
                "environment.num_envs": {
                    "distribution": "uniform_pow2",
                    "min": 4,
                    "max": 64,
                },
                "podracer.rollout_length": {
                    "distribution": "uniform_pow2",
                    "min": 32,
                    "max": 512,
                },
            },
            "num_steps": 500_000,
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 16,
            },
        },
        "gymnax/minatar/asterix": {
            "num_steps": 5_400_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "rollout_length": 8,
            },
            "algorithm": {
                "num_minibatches": 32,
                "update_epochs": 4,
                "gamma": 0.996,
                "gae_lambda": 0.925,
                "clip_coefficient": 0.175,
                "entropy_coefficient": 0.015,
                "value_coefficient": 0.745,
            },
            "recipe": {
                "features": 256,
                "layers": 1,
                "learning_rate": 0.00119,
                "max_grad_norm": 1.78,
            },
        },
        "gymnax/minatar/breakout": {
            "num_steps": 5_200_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "rollout_length": 8,
            },
            "algorithm": {
                "num_minibatches": 16,
                "update_epochs": 6,
                "gamma": 0.979,
                "gae_lambda": 0.63,
                "clip_coefficient": 0.111,
                "entropy_coefficient": 0.00115,
                "value_coefficient": 1.0,
                "normalize_advantage": True,
            },
            "recipe": {
                "features": 64,
                "layers": 4,
                "learning_rate": 0.00393,
                "max_grad_norm": 1.63,
            },
        },
        "gymnax/minatar/freeway": {
            "search_space": {
                "num_steps": {
                    "distribution": "log_normal",
                    "min": 6_500_000,
                    "max": 20_000_000,
                },
                "environment.num_envs": {
                    "distribution": "uniform_pow2",
                    "min": 64,
                    "max": 256,
                },
            },
            "num_steps": 12_200_000,
            "environment": {
                "num_envs": 256,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "algorithm": {
                "num_minibatches": 16,
                "update_epochs": 2,
                "gamma": 0.991,
                "gae_lambda": 0.747,
                "clip_coefficient": 0.33,
                "entropy_coefficient": 0.00203,
                "value_coefficient": 0.782,
            },
            "recipe": {
                "features": 64,
                "layers": 4,
                "learning_rate": 0.000746,
                "max_grad_norm": 2.07,
            },
        },
        "gymnax/minatar/space_invaders": {
            "num_steps": 5_900_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "rollout_length": 4,
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 3,
                "gamma": 0.994,
                "gae_lambda": 0.958,
                "clip_coefficient": 0.0694,
                "entropy_coefficient": 0.0269,
                "value_coefficient": 0.344,
            },
            "recipe": {
                "features": 64,
                "layers": 4,
                "learning_rate": 0.000982,
                "max_grad_norm": 0.224,
            },
        },
    },
)
