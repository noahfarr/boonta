import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import (RecordEpisodeStatistics, StickyAction)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    cell,
    stack,
    dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
    sticky_action_probability: float = 0.0,
):

    env = environments.make(**environment)
    env = StickyAction(env, probability=sticky_action_probability)
    num_actions = env.action_space().num_actions
    hidden_dim = cell.features
    env = instantiate(environment.auto_reset, env)

    torso = instantiate(stack)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs.astype(jnp.float32),
                    nn.Conv(16, (3, 3), padding="VALID", dtype=dtype),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(hidden_dim, dtype=dtype),
                    nn.relu,
                ]
            ),
        ),
        torso=torso,
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions, dtype=jnp.float32)),
            critic=nn.Dense(1, dtype=jnp.float32),
        ),
    )

    agent = RecurrentPPO(
        cfg=instantiate(algorithm),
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
    "recurrent_ppo",
    "gymnax/minatar",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 128,
                },
            },
            "environment": {
                "num_envs": 64,
            },
        },
        "gymnax/minatar": {
            "num_steps": 10_000_000,
            "environment": {
                "num_envs": 512,
            },
            "podracer": {
                "config": {
                    "rollout_length": 16,
                },
            },
        },
    },
)
