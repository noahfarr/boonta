import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import (FlattenObservation,
                                          RecordEpisodeStatistics, Stagger)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


def make(cfg, *, learning_rate: float = 3e-4, max_grad_norm: float = 0.5):
    env = environments.make(**cfg.environment)
    env = FlattenObservation(env)
    num_actions = env.action_space().num_actions

    env = instantiate(cfg.environment.auto_reset, env)
    env = Stagger(env, spread=cfg.environment.kwargs.size)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(64),
                    nn.tanh,
                    nn.Dense(64),
                    nn.tanh,
                ]
            ),
        ),
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions)),
            critic=nn.Dense(1),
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
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "gymnax/bsuite",
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 16,
                },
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
                "config": {
                    "rollout_length": 32,
                },
            },
            "environment": {
                "num_envs": 1024,
            },
        },
    },
)
