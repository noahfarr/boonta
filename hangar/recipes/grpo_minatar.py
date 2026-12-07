import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.grpo import GRPO
from boonta.environments.wrappers import Group, RecordEpisodeStatistics
from boonta.networks import Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe


def make(cfg, *, learning_rate: float = 0.00025, max_grad_norm: float = 0.5):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    env = instantiate(cfg.environment.auto_reset, env)
    env = Group(
        env,
        num_steps=cfg.podracer.config.rollout_length,
        group_size=cfg.algorithm.group_size,
    )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs.astype(jnp.float32),
                    nn.Conv(16, (3, 3), padding="VALID"),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(128),
                    nn.relu,
                ]
            ),
        ),
        head=Categorical(nn.Dense(num_actions)),
    )

    algorithm = GRPO(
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
    "grpo",
    "gymnax/minatar",
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 256,
                },
            },
            "environment": {
                "num_envs": 512,
            },
        },
        "gymnax/minatar": {
            "num_steps": 50_000_000,
        },
    },
)
