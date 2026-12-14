import operator

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe

MASKED_LOGIT = -1e9


class Table(nn.Module):
    features: int = 256
    layers: int = 2
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action=None, **kwargs):
        state = obs["observation"]
        for _ in range(self.layers):
            state = nn.relu(
                nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype)(
                    state
                )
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
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions

    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=Table(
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

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ippo",
    "bluffjax",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "bluffjax": {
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
        },
    },
)
