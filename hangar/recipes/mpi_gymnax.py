import math

import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.mpi import MPI, WorldModel
from boonta.environments.wrappers import RecordEpisodeStatistics, TransformAction
from boonta.networks import FeatureExtractor, FixedGaussian, Network
from boonta.networks.layers import Parameter

from . import recipe


def mlp(sizes, outputs=None):
    layers = [layer for size in sizes for layer in (nn.Dense(size), nn.elu)]
    return nn.Sequential(layers + ([nn.Dense(outputs)] if outputs else []))


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    learning_rate: float = 0.001,
    max_grad_norm: float = 1.0,
    action_noise: float = 0.3,
    penalty_learning_rate: float = 0.0003,
    initial_penalty: float = 1.0,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    obs_dim, *_ = env.observation_space().shape
    # the actor acts in [-1, 1], and the environment receives its action rescaled to the action space
    low, high = env.action_space().low, env.action_space().high
    env = TransformAction(env, lambda action: low + (action + 1.0) * (high - low) / 2)
    env = instantiate(environment.auto_reset, env)

    def adam():
        return optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(learning_rate))

    agent = MPI(
        cfg=instantiate(algorithm),
        actor=Network(
            feature_extractor=FeatureExtractor(observation_extractor=mlp([64, 64])),
            head=FixedGaussian(nn.Sequential([nn.Dense(action_dim), nn.tanh]), scale=action_noise),
        ),
        critic=Network(feature_extractor=FeatureExtractor(observation_extractor=mlp([64, 64])), head=nn.Dense(1)),
        world_model=WorldModel(dynamics=mlp([200, 200], obs_dim), reward=mlp([200, 200], 1)),
        buffer=instantiate(buffer),
        actor_optimizer=adam(),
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
    ["gymnax/classic_control/pendulum"],
    hyperparameters={
        "": {
            "num_steps": 20_000,
            "num_epochs": 20,
            "podracer": {"config": {"rollout_length": 1}},
            "environment": {"num_envs": 1},
        },
    },
)
