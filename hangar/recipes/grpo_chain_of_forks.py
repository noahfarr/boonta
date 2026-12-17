import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import Group, RecordEpisodeStatistics
from boonta.networks import Categorical, FeatureExtractor, Network

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    dtype,
    param_dtype,
    learning_rate: float = 0.001,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)
    env = Group(
        env,
        num_steps=podracer.rollout_length,
        group_size=algorithm.group_size,
    )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                ]
            ),
        ),
        head=Categorical(
            nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype)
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
    "grpo",
    "dune_sea/chain_of_forks",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 2048,
            "center": "${environment.num_envs}",
        },
        "algorithm.group_size": {
            "distribution": "uniform_pow2",
            "min": 2,
            "max": 32,
            "center": "${algorithm.group_size}",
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
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
    },
    hyperparameters={
        "": {
            "num_steps": 20_000_000,
            "algorithm": {
                "group_size": 8,
                "num_minibatches": 16,
                "update_epochs": 4,
                "gamma": 0.995,
            },
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 512,
            },
        },
    },
)
