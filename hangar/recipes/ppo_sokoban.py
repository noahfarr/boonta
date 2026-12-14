import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics, Stagger
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


def flatten(obs):
    return obs.reshape(*obs.shape[:-3], -1).astype(jnp.float32)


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

    env = instantiate(environment.auto_reset, env)
    env = Stagger(env, spread=120)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    flatten,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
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
    "jumanji/sokoban",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "jumanji/sokoban": {
            "num_steps": 100_000_000,
            "num_epochs": 50,
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "entropy_coefficient": 0.01,
                "normalize_advantage": True,
                "gamma": 0.99,
                "gae_lambda": 0.95,
            },
            "podracer": {
                "rollout_length": 64,
            },
            "environment": {
                "num_envs": 1024,
            },
        },
    },
)
