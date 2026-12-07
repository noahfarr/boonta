import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe
from . import schedules


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    dtype = cfg.network.dtype
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential([nn.Dense(256, dtype=dtype), nn.tanh]),
        ),
        torso=instantiate(cfg.stack),
        head=ActorCritic(
            actor=Categorical(nn.Sequential([nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(num_actions, dtype=jnp.float32)])),
            critic=nn.Sequential([nn.Dense(256, dtype=dtype), nn.tanh, nn.Dense(1, dtype=jnp.float32)]),
        ),
    )

    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps,
        passes=cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches,
    )

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "kinetix",
    hyperparameters={
        "kinetix": {
            "num_steps": 10_737_418_240,
            "algorithm": {
                "num_minibatches": 32,
                "update_epochs": 8,
                "clip_coefficient": 0.2,
                "entropy_coefficient": 0.01,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.9,
            },
            "cell": {
                "features": 256,
            },
            "podracer": {
                "config": {
                    "num_steps": 64,
                },
            },
            "environment": {
                "num_envs": 2048,
                "kwargs": {
                    "action_type": "discrete",
                    "observation_type": "symbolic_flat",
                },
            },
            "optimizer": {
                "lr": 5e-5,
                "max_grad_norm": 1.0,
            },
        },
    },
)
