"""MPI on the black-box air hockey task.

Raw actions mapped onto the challenge's bounds, each seat's centralized observation, and, when
constrained, the rules' penalties as a cost the world model learns to predict, graded by how far
each limit was exceeded. The window length of the model fit, the imagination horizon, the action
noise and the learning rates follow SuperMimic (arXiv 2610.28480); they were tuned there for
humanoid motion tracking, not here.
"""

import math

import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.mpi import WorldModel
from boonta.environments.wrappers import (
    LogInfo,
    RecordEpisodeStatistics,
    TransformReward,
)
from boonta.networks import FeatureExtractor, FixedGaussian, Network
from boonta.networks.layers import Parameter, RunningNorm

from . import recipe
from .air_hockey import BLOCK, OBSERVATION, PENALTY_WEIGHTS, Centralized, RawActions


def mlp(sizes, outputs=None):
    layers = [
        layer for size in sizes for layer in (nn.Dense(size), nn.LayerNorm(), nn.elu)
    ]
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
    model_width: int = 1024,
    game_reward: float = 1.0,
    constrained: bool = True,
    points: float = 1.0,
    penalty_learning_rate: float = 0.0003,
    initial_penalty: float = 1.0,
):
    env = environments.make(**environment)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = TransformReward(env, lambda reward: game_reward * reward)
    env = LogInfo(env, keys=("reach",))
    env = Centralized(RawActions(env), renewal=False)
    seats, obs_dim = env.observation_space().shape
    _, action_dim = env.action_space().shape

    def adam(*transforms, b2=0.999):
        return optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            *transforms,
            optax.adam(learning_rate, b2=b2),
        )

    agent = instantiate(
        algorithm,
        multi_agent=True,
        # the budget allows one point of penalty per block of the rules, spread over its steps
        budget=points / BLOCK,
    )(
        actor=Network(
            feature_extractor=FeatureExtractor(
                observation_extractor=nn.Sequential(
                    [
                        lambda obs: obs[..., :OBSERVATION],
                        RunningNorm(),
                        mlp([512, 256, 128]),
                    ]
                )
            ),
            head=FixedGaussian(
                nn.Sequential([nn.Dense(action_dim), nn.tanh]), scale=action_noise
            ),
        ),
        critic=Network(
            feature_extractor=FeatureExtractor(
                observation_extractor=nn.Sequential([RunningNorm(), mlp([256, 256])])
            ),
            head=nn.Dense(1),
        ),
        world_model=WorldModel(
            dynamics=mlp([model_width] * 3, seats * obs_dim),
            reward=mlp([256, 256], seats),
            termination=mlp([256, 256], seats),
            cost=mlp([256, 256], seats * len(PENALTY_WEIGHTS)) if constrained else None,
        ),
        buffer=instantiate(buffer),
        actor_optimizer=adam(optax.clip(max_actor_grad), b2=0.95),
        critic_optimizer=adam(),
        world_model_optimizer=adam(),
        penalty=Parameter(math.log(initial_penalty)),
        penalty_optimizer=optax.adam(penalty_learning_rate),
        # each rule broken during a step counts with its penalty weight, graded by how far it was broken
        cost=(lambda trajectory: trajectory.timesteps.info["violations"][1:])
        if constrained
        else None,
        cost_weights=PENALTY_WEIGHTS,
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "mpi",
    "air_hockey",
    hyperparameters={
        "": {
            "algorithm": {
                "horizon": 32,
                "gamma": 0.99,
                "world_model_updates": 4,
                "policy_updates": 1,
                "ensemble_size": 1,
            },
            "podracer": {"rollout_length": 4},
            "environment": {
                "num_envs": 2048,
                "kwargs": {"every_fault": True, "exact_cost": False},
            },
            "buffer": {
                "max_size": 2_048_000,
                "sample_batch_size": 2048,
                # nine timesteps hold the eight transitions of a model window
                "sample_sequence_length": 9,
                "min_length_time_axis": "${eval:'max(${buffer.sample_sequence_length}, ${buffer.sample_batch_size} // ${environment.num_envs})'}",
            },
            "num_steps": 100_000_000,
            "num_artifacts": 10,
            # float32, as in the runs before main moved to bfloat16
            "dtype": "float32",
            "metric": "trueskill/rating",
            "artifacts": {
                "trueskill": {
                    "_target_": "boonta.artifacts.TrueSkill",
                    "opponents": {
                        "hold": {"_target_": "hangar.recipes.air_hockey.Hold"},
                    },
                },
            },
        },
    },
)
