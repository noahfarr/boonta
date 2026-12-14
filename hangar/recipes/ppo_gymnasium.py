import flax.linen as nn
import jax.numpy as jnp
import optax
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

    space = env.action_space()
    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(
            nn.Dense(space.num_actions, dtype=jnp.float32, param_dtype=param_dtype)
        )
    else:
        action_dim, *_ = space.shape
        actor = Gaussian(
            nn.Dense(2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype)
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
        head=ActorCritic(
            actor=actor, critic=nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype)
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
    "gymnasium/cartpole",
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
