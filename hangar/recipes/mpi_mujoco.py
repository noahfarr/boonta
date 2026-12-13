import math

import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.mpi import MPI, WorldModel
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import FeatureExtractor, FixedGaussian, Network
from boonta.networks.layers import Parameter

from . import recipe


def mlp(sizes, outputs=None):
    layers = [layer for size in sizes for layer in (nn.Dense(size), nn.LayerNorm(), nn.elu)]
    return nn.Sequential(layers + ([nn.Dense(outputs)] if outputs else []))


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    learning_rate: float = 0.0002,
    max_grad_norm: float = 1.0,
    max_actor_grad: float = 0.1,
    action_noise: float = 0.1,
    penalty_learning_rate: float = 0.0003,
    initial_penalty: float = 1.0,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    obs_dim, *_ = env.observation_space().shape
    env = instantiate(environment.auto_reset, env)

    def adam(*transforms):
        return optax.chain(optax.clip_by_global_norm(max_grad_norm), *transforms, optax.adam(learning_rate))

    agent = MPI(
        cfg=instantiate(algorithm),
        actor=Network(
            feature_extractor=FeatureExtractor(observation_extractor=mlp([512, 256, 128])),
            head=FixedGaussian(nn.Sequential([nn.Dense(action_dim), nn.tanh]), scale=action_noise),
        ),
        critic=Network(
            feature_extractor=FeatureExtractor(observation_extractor=mlp([256, 256])),
            head=nn.Dense(1),
        ),
        world_model=WorldModel(
            dynamics=mlp([512, 512, 512], obs_dim),
            reward=mlp([256, 256], 1),
        ),
        buffer=instantiate(buffer),
        actor_optimizer=adam(optax.clip(max_actor_grad)),
        critic_optimizer=adam(),
        world_model_optimizer=adam(),
        penalty=Parameter(math.log(initial_penalty)),
        penalty_optimizer=optax.adam(penalty_learning_rate),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "mpi",
    ["brax/mujoco", "mujoco_playground/dm_control_suite"],
    hyperparameters={
        "": {
            "num_steps": 1_000_000,
            "num_epochs": 100,
            "podracer": {
                "config": {
                    "rollout_length": 4,
                },
            },
            "environment": {
                "num_envs": 1,
            },
        },
    },
)
