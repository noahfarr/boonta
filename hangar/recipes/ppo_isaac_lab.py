import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import (ClipAction, NormalizeObservation,
                                          RecordEpisodeStatistics)
from boonta.networks import ActorCritic, FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    learning_rate: float = 0.001,
    max_grad_norm: float = 1.0,
):
    env = environments.make(**environment)

    action_dim, *_ = env.action_space().shape

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=Identity()),
        head=ActorCritic(
            actor=Gaussian(
                nn.Sequential(
                    [
                        nn.Dense(512),
                        nn.elu,
                        nn.Dense(256),
                        nn.elu,
                        nn.Dense(128),
                        nn.elu,
                        nn.Dense(2 * action_dim),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(512),
                    nn.elu,
                    nn.Dense(256),
                    nn.elu,
                    nn.Dense(128),
                    nn.elu,
                    nn.Dense(1),
                ]
            ),
        ),
    )

    agent = PPO(
        cfg=instantiate(algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = ClipAction(env)
    env = NormalizeObservation(env)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "isaaclab",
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
        "isaaclab": {
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.005,
                "value_coefficient": 1.0,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "normalize_advantage": True,
            },
            "podracer": {
                "config": {
                    "rollout_length": 24,
                },
            },
            "num_steps": 150_000_000,
        },
        "isaaclab/classic/ant": {
            "algorithm": {
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "config": {
                    "rollout_length": 32,
                },
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 131_000_000,
        },
        "isaaclab/classic/cartpole": {
            "podracer": {
                "config": {
                    "rollout_length": 16,
                },
            },
            "num_steps": 10_000_000,
        },
        "isaaclab/classic/humanoid": {
            "algorithm": {
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "config": {
                    "rollout_length": 32,
                },
            },
            "recipe": {
                "learning_rate": 0.0001,
            },
            "num_steps": 131_000_000,
        },
        "isaaclab/locomotion/anymal_c_flat": {
            "num_steps": 30_000_000,
        },
        "isaaclab/locomotion/anymal_c_rough": {
            "num_steps": 147_000_000,
        },
        "isaaclab/manipulation/franka_cabinet": {
            "algorithm": {
                "entropy_coefficient": 0.001,
            },
            "podracer": {
                "config": {
                    "rollout_length": 96,
                },
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 157_000_000,
        },
        "isaaclab/manipulation/franka_lift": {
            "algorithm": {
                "entropy_coefficient": 0.006,
                "gamma": 0.98,
            },
            "recipe": {
                "learning_rate": 0.0001,
            },
            "num_steps": 147_000_000,
        },
        "isaaclab/manipulation/franka_reach": {
            "algorithm": {
                "update_epochs": 8,
                "entropy_coefficient": 0.001,
            },
            "num_steps": 98_000_000,
        },
        "isaaclab/manipulation/shadow_hand": {
            "environment": {
                "num_envs": 8192,
            },
            "podracer": {
                "config": {
                    "rollout_length": 16,
                },
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 655_000_000,
        },
        "isaaclab/multirotor/quadcopter": {
            "algorithm": {
                "entropy_coefficient": 0.0,
            },
            "recipe": {
                "learning_rate": 0.0005,
            },
            "num_steps": 20_000_000,
        },
    },
)
