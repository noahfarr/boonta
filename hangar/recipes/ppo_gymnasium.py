import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import (ActorCritic, Categorical, FeatureExtractor,
                             Gaussian, Network)

from . import recipe


def make(cfg, *, learning_rate: float = 0.00025, max_grad_norm: float = 0.5):
    env = environments.make(**cfg.environment)

    space = env.action_space()
    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(nn.Dense(space.num_actions))
    else:
        action_dim, *_ = space.shape
        actor = Gaussian(nn.Dense(2 * action_dim))

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(64),
                    nn.tanh,
                    nn.Dense(64),
                    nn.tanh,
                ]
            ),
        ),
        head=ActorCritic(actor=actor, critic=nn.Dense(1)),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "gymnasium/cartpole",
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 16,
                },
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
                "config": {
                    "rollout_length": 128,
                },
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
