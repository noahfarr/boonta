import math

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import get_method, instantiate

from boonta import environments
from boonta.environments.wrappers import (
    Group,
    RecordEpisodeStatistics,
    SameStepAutoReset,
    TransformAction,
)
from boonta.networks import SquashedGaussian
from boonta.networks.layers import Flatten
from boonta.podracers import anakin

from . import recipe


def mlp(widths: tuple[int, ...], dtype=None, param_dtype=jnp.float32) -> nn.Module:
    layers = [Flatten()]
    for width in widths[:-1]:
        layers += [nn.Dense(width, dtype=dtype, param_dtype=param_dtype), nn.tanh]
    return nn.Sequential(
        [*layers, nn.Dense(widths[-1], dtype=jnp.float32, param_dtype=param_dtype)]
    )


def make(
    *,
    environment,
    algorithm,
    podracer,
    dtype,
    param_dtype,
    learning_rate: float = 0.02,
    hidden_sizes: tuple[int, ...] = (64, 64),
):
    if get_method(podracer._target_) is not anakin.Anakin:
        raise ValueError("EGGROLL requires the anakin podracer.")

    env = environments.make(**environment)
    action_space = env.action_space()
    low, high = action_space.low, action_space.high
    network = SquashedGaussian(
        mlp(
            (*hidden_sizes, 2 * math.prod(action_space.shape)),
            dtype=dtype,
            param_dtype=param_dtype,
        )
    )
    env = TransformAction(env, lambda action: low + (action + 1.0) * 0.5 * (high - low))

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.adam(learning_rate),
    )
    env = instantiate(environment.auto_reset, env)
    if not isinstance(env, SameStepAutoReset):
        raise ValueError("EGGROLL requires same-step auto-reset.")
    env = Group(env, num_steps=podracer.rollout_length)
    env = RecordEpisodeStatistics(env, gamma=1.0)
    return {"algorithm": agent, "environment": env}


recipe(
    make,
    "eggroll",
    "brax/mujoco",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.3,
            "center": "${recipe.learning_rate}",
        },
        "algorithm.sigma": {
            "distribution": "log_normal",
            "min": 0.005,
            "max": 0.5,
            "center": "${algorithm.sigma}",
        },
        "algorithm.population_size": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 512,
            "center": "${algorithm.population_size}",
        },
        "algorithm.rank": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 16,
            "center": "${algorithm.rank}",
        },
    },
    hyperparameters={
        "": {
            "num_steps": 100_000_000,
            "metric": "eggroll/fitness_mean",
            "algorithm": {
                "population_size": 256,
                "rank": 1,
                "sigma": 0.05,
            },
            "podracer": {
                "rollout_length": 1000,
            },
            "environment": {
                "num_envs": 512,
            },
        },
    },
)
