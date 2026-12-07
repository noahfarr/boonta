import operator

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordMultiAgentEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network
from boonta.networks.layers import Flatten

from . import recipe

MASKED_LOGIT = -1e9


class Board(nn.Module):
    features: int = 256
    layers: int = 2

    @nn.compact
    def __call__(self, obs, action=None, reward=None, done=None, **kwargs):
        state = Flatten(start_dim=-3)(obs["board"])
        for _ in range(self.layers):
            state = nn.relu(nn.Dense(self.features)(state))
        return {"state": state, "mask": obs["mask"]}


class Masked(nn.Module):
    num_actions: int

    @nn.compact
    def __call__(self, x):
        logits = nn.Dense(self.num_actions)(x["state"])
        return jnp.where(x["mask"], logits, MASKED_LOGIT)


def make(cfg, *, learning_rate: float = 3e-4, max_grad_norm: float = 0.5):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions

    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=Board(
            features=cfg.network.features, layers=cfg.network.layers
        ),
        head=ActorCritic(
            actor=Categorical(Masked(num_actions)),
            critic=nn.Sequential([operator.itemgetter("state"), nn.Dense(1)]),
        ),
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
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ippo",
    "dune_sea/connectx",
    search_space="ippo/dune_sea/connectx",
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "num_steps": 16,
                },
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "dune_sea/connectx": {
            "num_steps": 20_000_000,
            "environment": {
                "num_envs": 1024,
            },
            "podracer": {
                "config": {
                    "num_steps": 32,
                },
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "gamma": 1.0,
                "gae_lambda": 0.95,
                "entropy_coefficient": 0.01,
            },
            "network": {
                "features": 256,
                "layers": 2,
            },
            "score": "gauntlet/mean",
            "artisans": {
                "gauntlet": {
                    "_target_": "boonta.artisans.Gauntlet",
                    "opponents": {
                        "random": {
                            "_target_": "boonta.environments.dune_sea.connectx.uniform",
                            "_partial_": True,
                        },
                        "negamax_1": {
                            "_target_": "boonta.environments.dune_sea.connectx.Negamax",
                            "depth": 1,
                            "rows": "${environment.kwargs.rows}",
                            "columns": "${environment.kwargs.columns}",
                            "inarow": "${environment.kwargs.inarow}",
                        },
                        "negamax_2": {
                            "_target_": "boonta.environments.dune_sea.connectx.Negamax",
                            "depth": 2,
                            "rows": "${environment.kwargs.rows}",
                            "columns": "${environment.kwargs.columns}",
                            "inarow": "${environment.kwargs.inarow}",
                        },
                        "negamax_4": {
                            "_target_": "boonta.environments.dune_sea.connectx.Negamax",
                            "depth": 4,
                            "rows": "${environment.kwargs.rows}",
                            "columns": "${environment.kwargs.columns}",
                            "inarow": "${environment.kwargs.inarow}",
                        },
                        "negamax_6": {
                            "_target_": "boonta.environments.dune_sea.connectx.Negamax",
                            "depth": 6,
                            "rows": "${environment.kwargs.rows}",
                            "columns": "${environment.kwargs.columns}",
                            "inarow": "${environment.kwargs.inarow}",
                        },
                    },
                },
            },
        },
    },
)
