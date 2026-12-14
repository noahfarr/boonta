import operator

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.wrappers import Magnet
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network
from boonta.networks.layers import Flatten

from . import recipe

MASKED_LOGIT = -1e9


class Board(nn.Module):
    features: int = 256
    layers: int = 2
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action=None, **kwargs):
        state = Flatten(start_dim=-3)(obs["board"])
        for _ in range(self.layers):
            state = nn.relu(
                nn.Dense(
                    self.features, dtype=self.dtype, param_dtype=self.param_dtype
                )(state)
            )
        return {"state": state, "mask": obs["mask"]}


class Masked(nn.Module):
    num_actions: int
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        logits = nn.Dense(
            self.num_actions, dtype=jnp.float32, param_dtype=self.param_dtype
        )(x["state"])
        return jnp.where(x["mask"], logits, MASKED_LOGIT)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 3e-4,
    max_grad_norm: float = 0.5,
    features: int = 256,
    layers: int = 2,
    magnet_coefficient: float = 0.0,
    magnet_decay: float = 0.99,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions

    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=Board(
            features=features, layers=layers, dtype=dtype, param_dtype=param_dtype
        ),
        head=ActorCritic(
            actor=Categorical(Masked(num_actions, param_dtype=param_dtype)),
            critic=nn.Sequential(
                [
                    operator.itemgetter("state"),
                    nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                ]
            ),
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )
    if magnet_coefficient > 0.0:
        agent = Magnet(agent, coefficient=magnet_coefficient, decay=magnet_decay)

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ippo",
    "dune_sea/connectx",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5e7,
            "max": 2e9,
            "center": 7.14e8,
            "scale": 1.92,
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 512,
            "max": 65536,
            "center": 16384,
            "scale": 8.33,
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 2,
            "max": 32,
            "center": 8,
            "scale": 3.33,
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 32,
            "center": 4,
            "scale": 5.0,
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 8,
            "center": 6,
            "scale": 8.33,
        },
        "recipe.features": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
            "center": 512,
            "scale": 5.0,
        },
        "recipe.layers": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 4,
            "center": 2,
            "scale": 3.33,
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 3e-3,
            "center": 1.46e-3,
            "scale": 3.61,
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.05,
            "max": 5.0,
            "center": 2.44,
            "scale": 2.81,
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.5,
            "center": 0.0994,
            "scale": 6.66,
        },
        "algorithm.gae_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.995,
            "center": 0.989,
            "scale": 3.26,
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.1,
            "max": 0.5,
            "center": 0.155,
            "scale": 0.57,
        },
        "algorithm.value_coefficient": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": 0.723,
            "scale": 1.9,
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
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
                "rollout_length": 32,
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "gamma": 1.0,
                "gae_lambda": 0.95,
                "entropy_coefficient": 0.01,
            },
            "metric": "trueskill/rating",
            "artifacts": {
                "trueskill": {
                    "_target_": "boonta.artifacts.TrueSkill",
                    "opponents": {
                        "random": {
                            "_target_": "boonta.environments.dune_sea.connectx.Uniform",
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
    curricula={
        "league": {"dune_sea/connectx": {}},
        "neupl": {"dune_sea/connectx": {}},
    },
)
