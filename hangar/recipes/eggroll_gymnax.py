import math

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import get_method, instantiate

from boonta import environments
from boonta.algorithms.eggroll import EGGROLL
from boonta.environments.wrappers import (
    Group,
    RecordEpisodeStatistics,
    SameStepAutoReset,
    TransformAction,
)
from boonta.networks import Categorical, SquashedGaussian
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
    learning_rate: float = 0.01,
    hidden_sizes: tuple[int, ...] = (64, 64),
):
    if get_method(podracer._target_) is not anakin.Anakin:
        raise ValueError("EGGROLL requires the anakin podracer")

    env = environments.make(**environment)
    action_space = env.action_space()
    widths = tuple(hidden_sizes)
    if jnp.issubdtype(action_space.dtype, jnp.integer):
        network = Categorical(
            mlp(
                widths + (action_space.num_actions,),
                dtype=dtype,
                param_dtype=param_dtype,
            )
        )
    else:
        low, high = action_space.low, action_space.high
        network = SquashedGaussian(
            mlp(
                widths + (2 * math.prod(action_space.shape),),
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
        raise ValueError("EGGROLL requires same-step auto-reset")
    env = Group(env, num_steps=podracer.rollout_length)
    env = RecordEpisodeStatistics(env, gamma=1.0)
    return {"algorithm": agent, "environment": env}


recipe(
    make,
    "eggroll",
    ["brax/mujoco", "gymnax/classic_control", "gymnax/minatar"],
    hyperparameters={
        "": {
            "metric": "eggroll/fitness_mean",
            "podracer": {
                "rollout_length": 500,
            },
            "environment": {
                "num_envs": 256,
            },
        },
        "gymnax/minatar/breakout": {
            "podracer": {
                "rollout_length": 64,
            },
        },
    },
)
