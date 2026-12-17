import operator

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import Group, RecordEpisodeStatistics, Vectorize
from boonta.networks import ActorCritic, Categorical, Network
from boonta.networks.layers import Flatten

from . import recipe

MASKED_LOGIT = -1e9


class View(nn.Module):
    sizes: tuple[int, ...]
    features: int = 128
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action=None, **kwargs):
        view = obs["view"].astype(jnp.int32)
        planes = jnp.concatenate(
            [
                jax.nn.one_hot(
                    view[..., channel], size, dtype=self.dtype or jnp.float32
                )
                for channel, size in enumerate(self.sizes)
            ],
            axis=-1,
        )
        state = nn.Sequential(
            [
                Flatten(start_dim=-3),
                nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype),
                nn.relu,
                nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype),
                nn.relu,
            ]
        )(planes)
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
):
    env = environments.make(**environment)

    num_actions = env.action_space().num_actions
    sizes = tuple(int(size) for size in env.observation_space()["view"].high + 1)
    time_limit = env.time_limit()

    env = Vectorize(env, num_envs=environment.num_envs)
    env = Group(env, num_steps=time_limit)

    network = Network(
        feature_extractor=View(sizes=sizes, dtype=dtype, param_dtype=param_dtype),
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

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "ippo",
    "mapox",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 512,
            "max": 8192,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 4,
            "max": 64,
            "center": "${podracer.rollout_length}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 64,
            "center": "${algorithm.num_minibatches}",
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 8,
            "center": "${algorithm.update_epochs}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.01,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.gae_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.99,
            "center": "${algorithm.gae_lambda}",
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-4,
            "max": 0.3,
            "center": "${algorithm.entropy_coefficient}",
        },
        "algorithm.value_coefficient": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 5.0,
            "center": "${algorithm.value_coefficient}",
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
        "mapox": {
            "num_steps": 20_000_000,
            "environment": {
                "num_envs": 2048,
            },
            "podracer": {
                "rollout_length": 16,
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "entropy_coefficient": 0.01,
            },
        },
    },
)
