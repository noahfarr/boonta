import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import (
    FlattenObservation,
    RecordEpisodeStatistics,
    Stagger,
)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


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
    env = FlattenObservation(env)
    num_actions = env.action_space().num_actions

    env = instantiate(environment.auto_reset, env)
    env = Stagger(env, spread=environment.kwargs.size)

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
            actor=Categorical(
                nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype)
            ),
            critic=nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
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
    "gymnax/bsuite",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "gymnax/bsuite": {
            "num_steps": 50_000_000,
            "algorithm": {
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "num_minibatches": 8,
                "update_epochs": 4,
                "entropy_coefficient": 0.01,
                "normalize_advantage": True,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "environment": {
                "num_envs": 1024,
            },
        },
    },
)
