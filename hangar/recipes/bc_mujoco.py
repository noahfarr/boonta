import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import datasets, environments
from boonta.environments.wrappers import ClipAction, RecordEpisodeStatistics
from boonta.networks import FeatureExtractor, Gaussian, Network

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dataset,
    dtype,
    param_dtype,
    learning_rate: float = 0.0003,
):
    env = ClipAction(environments.make(**environment))
    action_dim, *_ = env.action_space().shape
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=Gaussian(
            nn.Dense(2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.adam(learning_rate),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env)
    return {
        "algorithm": agent,
        "environment": env,
        "dataset": datasets.make(**dataset),
        "pit": pit,
    }


recipe(
    make,
    "bc",
    ["brax/mujoco", "gymnasium/mujoco"],
    podracer="quadinaros",
    search_space={
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "algorithm.batch_size": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
            "center": "${algorithm.batch_size}",
        },
    },
    hyperparameters={
        "": {
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "num_updates": 64,
            },
            "num_steps": 256_000_000,
        },
        "gymnasium/mujoco": {
            "environment": {
                "num_envs": 64,
            },
        },
        "brax/mujoco": {
            "environment": {
                "kwargs": {
                    "backend": "mjx",
                },
            },
        },
    },
)
