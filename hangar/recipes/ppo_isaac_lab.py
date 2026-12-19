import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import (
    ClipAction,
    RecordEpisodeStatistics,
)
from boonta.networks import ActorCritic, FeatureExtractor, Gaussian, Network
from boonta.networks.layers import RunningNorm

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 0.001,
    max_grad_norm: float = 1.0,
):
    env = environments.make(**environment)

    action_dim, *_ = env.action_space().shape

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=RunningNorm()),
        head=ActorCritic(
            actor=Gaussian(
                nn.Sequential(
                    [
                        nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                        nn.elu,
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.elu,
                        nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                        nn.elu,
                        nn.Dense(
                            2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.elu,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.elu,
                    nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                    nn.elu,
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

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = ClipAction(env)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "ppo",
    "isaaclab",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 50_000_000,
            "max": 1_000_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 1024,
            "max": 16_384,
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
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.01,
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
        "isaaclab": {
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.005,
                "value_coefficient": 1.0,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "normalize_advantage": True,
            },
            "podracer": {
                "rollout_length": 24,
            },
            "num_steps": 150_000_000,
        },
        "isaaclab/classic/ant": {
            "algorithm": {
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 131_000_000,
        },
        "isaaclab/classic/cartpole": {
            "search_space": {
                "num_steps": {
                    "distribution": "log_normal",
                    "min": 2_500_000,
                    "max": 10_000_000,
                },
            },
            "podracer": {
                "rollout_length": 16,
            },
            "num_steps": 10_000_000,
        },
        "isaaclab/classic/humanoid": {
            "algorithm": {
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "recipe": {
                "learning_rate": 0.0001,
            },
            "num_steps": 131_000_000,
        },
        "isaaclab/manipulation/franka_cabinet": {
            "algorithm": {
                "entropy_coefficient": 0.001,
            },
            "podracer": {
                "rollout_length": 96,
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 157_000_000,
        },
        "isaaclab/manipulation/franka_lift": {
            "algorithm": {
                "entropy_coefficient": 0.006,
                "gamma": 0.98,
            },
            "recipe": {
                "learning_rate": 0.0001,
            },
            "num_steps": 147_000_000,
        },
        "isaaclab/manipulation/franka_reach": {
            "search_space": {
                "num_steps": {
                    "distribution": "log_normal",
                    "min": 5_000_000,
                    "max": 100_000_000,
                },
            },
            "algorithm": {
                "update_epochs": 8,
                "entropy_coefficient": 0.001,
            },
            "num_steps": 98_000_000,
        },
        "isaaclab/manipulation/shadow_hand": {
            "environment": {
                "num_envs": 8192,
            },
            "podracer": {
                "rollout_length": 16,
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 655_000_000,
        },
    },
)
