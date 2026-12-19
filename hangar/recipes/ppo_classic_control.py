import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import ClipAction, RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Gaussian, Network

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 0.0025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    space = env.action_space()
    if not jnp.issubdtype(space.dtype, jnp.integer):
        env = ClipAction(env)
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(
            nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(
                        space.num_actions, dtype=jnp.float32, param_dtype=param_dtype
                    ),
                ]
            )
        )
    else:
        action_dim, *_ = space.shape
        actor = Gaussian(
            nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(
                        2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype
                    ),
                ]
            )
        )

    network = Network(
        head=ActorCritic(
            actor=actor,
            critic=nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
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
    ["gymnax/classic_control", "gymnasium/classic_control"],
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 500_000,
            "max": 10_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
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
                "rollout_length": 32,
            },
            "environment": {
                "num_envs": 512,
            },
        },
        "gymnax/classic_control": {
            "num_steps": 2_000_000,
            "algorithm": {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "num_minibatches": 8,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.01,
            },
        },
        "gymnasium/classic_control": {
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
            "num_steps": 200_000,
            "algorithm": {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "num_minibatches": 4,
                "update_epochs": 4,
                "normalize_advantage": True,
                "entropy_coefficient": 0.01,
            },
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 16,
            },
        },
    },
)
