import flax.linen as nn
import jax.numpy as jnp
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    dtype = cfg.network.dtype
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(512, dtype=dtype),
                        nn.tanh,
                        nn.Dense(512, dtype=dtype),
                        nn.tanh,
                        nn.Dense(512, dtype=dtype),
                        nn.tanh,
                        nn.Dense(num_actions, dtype=jnp.float32),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(512, dtype=dtype),
                    nn.tanh,
                    nn.Dense(512, dtype=dtype),
                    nn.tanh,
                    nn.Dense(512, dtype=dtype),
                    nn.tanh,
                    nn.Dense(1, dtype=jnp.float32),
                ]
            ),
        ),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=instantiate(cfg.optimizer),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "craftax",
    hyperparameters={
        "craftax": {
            "num_steps": 1_000_000_000,
        },
    },
)
