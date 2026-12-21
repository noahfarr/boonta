import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import (
    ActorCritic,
    Categorical,
    FeatureExtractor,
    Gaussian,
    Network,
)

from . import recipe

WIDTH = 64


class SpreadScale(nn.Module):
    action_dim: int
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            dtype=jnp.float32,
            param_dtype=self.param_dtype,
        )(x)
        scale = self.param(
            "scale",
            constant(float(np.log(np.expm1(1.0 - 1e-3)))),
            (self.action_dim,),
            self.param_dtype,
        )
        return jnp.concatenate([mean, jnp.broadcast_to(scale, mean.shape)], axis=-1)


def trunk(
    output: nn.Module, scale: float, dtype=None, param_dtype=jnp.float32
) -> nn.Sequential:
    return nn.Sequential(
        [
            nn.Dense(
                WIDTH,
                kernel_init=orthogonal(scale),
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            nn.Dense(
                WIDTH,
                kernel_init=orthogonal(scale),
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            output,
        ]
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    stack,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    space = env.action_space()

    env = instantiate(environment.auto_reset, env)

    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(
            trunk(
                nn.Dense(
                    space.num_actions,
                    kernel_init=orthogonal(0.01),
                    dtype=jnp.float32,
                    param_dtype=param_dtype,
                ),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        )
    else:
        (action_dim,) = space.shape
        actor = Gaussian(
            trunk(
                SpreadScale(action_dim, param_dtype=param_dtype),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(
                        WIDTH,
                        kernel_init=orthogonal(np.sqrt(2)),
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.relu,
                ]
            )
        ),
        torso=instantiate(stack),
        head=ActorCritic(
            actor=actor,
            critic=trunk(
                nn.Dense(
                    1,
                    kernel_init=orthogonal(1.0),
                    dtype=jnp.float32,
                    param_dtype=param_dtype,
                ),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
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
    "recurrent_ppo",
    "dune_sea/t_maze",
    groups={
        "torso": "gru",
        "stack": "default",
    },
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 500_000,
            "max": 10_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 256,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 32,
            "max": 512,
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
        "torso.features": {
            "distribution": "uniform_pow2",
            "min": 32,
            "max": 256,
            "center": "${torso.features}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 64,
            },
        },
    },
)
