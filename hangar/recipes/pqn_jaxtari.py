import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten
from boonta.utils import log_schedule

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 10.0,
    exploration_start: float = 1.0,
    exploration_end: float = 0.01,
    exploration_fraction: float = 0.1,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    epsilon_schedule = log_schedule(
        optax.linear_schedule(
            exploration_start,
            exploration_end,
            int(num_steps * exploration_fraction),
        ),
        "exploration/epsilon",
    )
    gradient_steps = max(
        num_steps
        // (environment.num_envs * podracer.rollout_length)
        * algorithm.update_epochs
        * algorithm.num_minibatches,
        1,
    )
    schedule = log_schedule(
        optax.linear_schedule(learning_rate, 0.0, gradient_steps),
        "optimizer/learning_rate",
    )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: (
                        jnp.moveaxis(obs[..., 0], -3, -1).astype(dtype or jnp.float32)
                        / 255.0
                    ),
                    nn.Conv(
                        32,
                        (8, 8),
                        strides=(4, 4),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Conv(
                        64,
                        (4, 4),
                        strides=(2, 2),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Conv(
                        64,
                        (3, 3),
                        strides=(1, 1),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=EpsilonGreedy(
            nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        exploration_schedule=epsilon_schedule,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(schedule),
        ),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "pqn",
    "jaxtari",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 256,
            "max": 4096,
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
            "max": 32,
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
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.5,
            "max": 50.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.q_lambda": {
            "distribution": "logit_normal",
            "min": 0.3,
            "max": 0.95,
            "center": "${algorithm.q_lambda}",
        },
        "recipe.exploration_end": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.1,
            "center": "${recipe.exploration_end}",
        },
        "recipe.exploration_fraction": {
            "distribution": "log_normal",
            "min": 0.01,
            "max": 0.5,
            "center": "${recipe.exploration_fraction}",
        },
    },
    hyperparameters={
        "": {
            "num_steps": 50_000_000,
            "algorithm": {
                "num_minibatches": 32,
                "update_epochs": 2,
                "gamma": 0.99,
                "q_lambda": 0.65,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "environment": {
                "num_envs": 1024,
            },
        },
    },
)
