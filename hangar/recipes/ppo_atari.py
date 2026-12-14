import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network
from boonta.networks.layers import Flatten

from . import recipe


def tower(outputs, dtype, param_dtype):
    return nn.Sequential(
        [
            lambda obs: jnp.moveaxis(obs, -3, -1).astype(dtype or jnp.float32) / 255.0,
            nn.Conv(
                32,
                (8, 8),
                strides=(4, 4),
                padding="VALID",
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            nn.Conv(
                64,
                (4, 4),
                strides=(2, 2),
                padding="VALID",
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            nn.Conv(
                64,
                (3, 3),
                strides=(1, 1),
                padding="VALID",
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            Flatten(start_dim=-3),
            nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
            nn.relu,
            nn.Dense(outputs, dtype=jnp.float32, param_dtype=param_dtype),
        ]
    )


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
    import ale_py
    import gymnasium

    gymnasium.register_envs(ale_py)
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions

    network = Network(
        head=ActorCritic(
            actor=Categorical(tower(num_actions, dtype, param_dtype)),
            critic=tower(1, dtype, param_dtype),
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "gymnasium/atari",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "gymnasium": {
            "num_steps": 500_000,
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 4,
                "normalize_advantage": True,
            },
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 16,
            },
            "recipe": {
                "learning_rate": 0.003,
            },
        },
    },
)
