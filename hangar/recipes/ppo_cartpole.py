import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe
from . import schedules


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    dtype = cfg.network.dtype
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [nn.Dense(64, dtype=dtype), nn.tanh, nn.Dense(64, dtype=dtype), nn.tanh, nn.Dense(num_actions, dtype=jnp.float32)]
                )
            ),
            critic=nn.Sequential([nn.Dense(64, dtype=dtype), nn.tanh, nn.Dense(64, dtype=dtype), nn.tanh, nn.Dense(1, dtype=jnp.float32)]),
        ),
    )

    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps,
        passes=cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches,
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(learning_rate, eps=cfg.optimizer.eps),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "gymnax/classic_control",
    hyperparameters={
        "gymnax/classic_control": {
            "num_steps": 20_000_000,
            "algorithm": {
                "gae_lambda": 0.95,
                "num_minibatches": 8,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "config": {
                    "num_steps": 32,
                },
            },
            "environment": {
                "num_envs": 4096,
            },
        },
    },
)
