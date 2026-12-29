from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.curricula import ler, per
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten
from boonta.utils import add_feature_axis, log_schedule, remove_feature_axis

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 0.0001,
    max_grad_norm: float = 10.0,
    exploration_start: float = 1.0,
    exploration_end: float = 0.01,
    exploration_fraction: float = 0.1,
):
    import ale_py
    import gymnasium

    gymnasium.register_envs(ale_py)
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions

    schedule = optax.linear_schedule(
        exploration_start,
        exploration_end,
        int(num_steps * exploration_fraction),
    )
    epsilon_schedule = log_schedule(schedule, "exploration/epsilon")

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: (
                        jnp.moveaxis(obs, -3, -1).astype(dtype or jnp.float32) / 255.0
                    ),
                    nn.Conv(
                        32,
                        (8, 8),
                        strides=(4, 4),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Conv(
                        64,
                        (4, 4),
                        strides=(2, 2),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Conv(
                        64,
                        (3, 3),
                        strides=(1, 1),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=EpsilonGreedy(
            nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        exploration_schedule=epsilon_schedule,
        buffer=instantiate(buffer),
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    curriculum = instantiate(curriculum)
    if curriculum.func is per.make:
        def score(state, trajectory, key):
            del key
            num_steps, batch_size, *_ = trajectory.rewards.shape
            (
                observations,
                next_observations,
                actions,
                rewards,
                terminations,
                truncations,
            ) = jax.tree.map(
                lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
                (
                    trajectory.observations,
                    trajectory.next_observations,
                    trajectory.actions,
                    trajectory.rewards,
                    trajectory.terminations,
                    trajectory.truncations,
                ),
            )
            next_q_values = network.apply(
                state.target_params, next_observations, temperature=1.0
            ).preferences
            target_q_value = rewards + agent.gamma * (1.0 - terminations) * jnp.max(
                next_q_values, axis=-1
            )
            q_values = network.apply(
                state.params, observations, temperature=1.0
            ).preferences
            q_value = remove_feature_axis(
                jnp.take_along_axis(q_values, add_feature_axis(actions), axis=-1)
            )
            errors = jnp.abs(q_value - target_q_value) * (1.0 - truncations)
            return errors.reshape(num_steps, batch_size).mean(axis=0)

        curriculum = partial(curriculum, score=score)
    if curriculum.func is ler.make:
        curriculum = partial(
            curriculum,
            score=ler.discrete_learnability(
                policy=lambda state, obs: network.apply(
                    state.target_params, obs, temperature=schedule(state.step)
                ),
            ),
        )
    agent, env, pit = curriculum(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "dqn",
    "gymnasium/atari",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 500_000,
            "max": 10_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 4,
            "max": 64,
            "center": "${environment.num_envs}",
        },
        "algorithm.updates_per_step": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 64,
            "center": "${algorithm.updates_per_step}",
        },
        "buffer.sample_batch_size": {
            "distribution": "uniform_pow2",
            "min": 32,
            "max": 512,
            "center": "${buffer.sample_batch_size}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.5,
            "max": 50.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.tau": {
            "distribution": "log_normal",
            "min": 5e-4,
            "max": 0.1,
            "center": "${algorithm.tau}",
        },
        "recipe.exploration_end": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.1,
            "center": "${recipe.exploration_end}",
        },
        "recipe.exploration_fraction": {
            "distribution": "log_normal",
            "min": 0.01,
            "max": 0.5,
            "center": "${recipe.exploration_fraction}",
        },
    },
    hyperparameters={
        "": {
            "num_steps": 10_000_000,
            "algorithm": {
                "updates_per_step": 2,
                "gamma": 0.99,
                "tau": 0.005,
            },
            "podracer": {
                "rollout_length": 1,
            },
            "environment": {
                "num_envs": 16,
            },
            "buffer": {
                "max_size": 100_000,
                "sample_batch_size": 64,
            },
        },
    },
    curricula={
        "per": {"": {}},
        "ler": {"": {}},
    },
)
