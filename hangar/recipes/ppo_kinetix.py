import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 5e-5,
    max_grad_norm: float = 1.0,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    network = Network(
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(
                            num_actions, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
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
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "ppo",
    "kinetix",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 500_000_000,
            "max": 10_000_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 512,
            "max": 8192,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 256,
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
        "kinetix": {
            "num_steps": 10_737_418_240,
            "algorithm": {
                "num_minibatches": 32,
                "update_epochs": 8,
                "clip_coefficient": 0.2,
                "entropy_coefficient": 0.01,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.9,
            },
            "podracer": {
                "rollout_length": 64,
            },
            "environment": {
                "num_envs": 2048,
                "kwargs": {
                    "action_type": "discrete",
                    "observation_type": "symbolic_flat",
                },
            },
        },
    },
    curricula={
        "plr": {
            "kinetix": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.kinetix.level_sampler",
                    },
                },
            },
        },
        "sgs": {
            "kinetix": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.kinetix.level_sampler",
                    },
                    "success_key": "GoalR",
                },
            },
        },
    },
)
