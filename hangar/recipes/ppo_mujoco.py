import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import (
    ClipAction,
    NormalizeObservation,
    NormalizeReward,
    RecordEpisodeStatistics,
)
from boonta.networks import ActorCritic, FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=Identity()),
        head=ActorCritic(
            actor=Gaussian(
                nn.Sequential(
                    [
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(
                            2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype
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
            optax.adam(
                learning_rate,
            ),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = NormalizeReward(NormalizeObservation(ClipAction(env)), gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    ["brax/mujoco", "mujoco_playground/dm_control_suite"],
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "brax": {
            "num_steps": 50_000_000,
            "algorithm": {
                "gae_lambda": 0.95,
                "num_minibatches": 32,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "mujoco_playground": {
            "num_steps": 60_000_000,
            "algorithm": {
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "num_minibatches": 32,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
    },
)
