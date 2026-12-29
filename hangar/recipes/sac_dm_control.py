from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.curricula import ler, per
from boonta.environments.wrappers import RecordEpisodeStatistics, TransformAction
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity, Parameter, RunningNorm
from boonta.utils import remove_feature_axis

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    dtype,
    param_dtype,
    actor_learning_rate: float = 0.0003,
    critic_learning_rate: float = 0.0003,
    alpha_learning_rate: float = 0.0003,
):
    env = environments.make(**environment)
    action_space = env.action_space()
    action_dim, *_ = action_space.shape
    low, high = action_space.low, action_space.high
    env = TransformAction(env, lambda action: low + (action + 1.0) * 0.5 * (high - low))
    env = instantiate(environment.auto_reset, env)

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    RunningNorm(),
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.swish,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.swish,
                ]
            ),
        ),
        head=SquashedGaussian(
            nn.Dense(2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=RunningNorm(),
            action_extractor=Identity(),
        ),
        head=nn.vmap(
            nn.Sequential,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=2,
        )(
            [
                nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                nn.swish,
                nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
            ]
        ),
    )

    agent = instantiate(algorithm, target_entropy=-float(action_dim))(
        actor=actor,
        critic=critic,
        alpha=Parameter(),
        buffer=instantiate(buffer),
        actor_optimizer=optax.adam(actor_learning_rate),
        critic_optimizer=optax.adam(critic_learning_rate),
        alpha_optimizer=optax.adam(alpha_learning_rate),
    )

    curriculum = instantiate(curriculum)
    if curriculum.func is per.make:
        def score(state, trajectory, key):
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
            alpha = jnp.exp(agent.alpha.apply(state.alpha_params))
            next_action, next_log_prob = actor.apply(
                state.params, next_observations, temperature=1.0
            ).sample_and_log_prob(seed=key)
            next_q_value = remove_feature_axis(
                critic.apply(state.target_critic_params, next_observations, next_action)
            )
            target_q_value = rewards + agent.gamma * (1.0 - terminations) * (
                jnp.min(next_q_value, axis=0) - alpha * next_log_prob
            )
            q_value = remove_feature_axis(
                critic.apply(state.critic_params, observations, actions)
            )
            errors = jnp.abs(q_value - target_q_value).mean(axis=0) * (
                1.0 - truncations
            )
            return errors.reshape(num_steps, batch_size).mean(axis=0)

        curriculum = partial(curriculum, score=score)
    if curriculum.func is ler.make:
        curriculum = partial(
            curriculum,
            score=ler.continuous_learnability(
                policy=lambda state, obs: actor.apply(
                    state.params, obs, temperature=1.0
                ),
                critic=lambda state, obs, actions: critic.apply(
                    state.target_critic_params, obs, actions
                ),
            ),
        )
    agent, env, pit = curriculum(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "sac",
    "mujoco_playground/dm_control_suite",
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 500_000,
            "max": 10_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 512,
            "center": "${environment.num_envs}",
        },
        "algorithm.updates_per_step": {
            "distribution": "uniform_pow2",
            "min": 8,
            "max": 128,
            "center": "${algorithm.updates_per_step}",
        },
        "buffer.sample_batch_size": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
            "center": "${buffer.sample_batch_size}",
        },
        "recipe.actor_learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 0.003,
            "center": "${recipe.actor_learning_rate}",
        },
        "recipe.critic_learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 0.003,
            "center": "${recipe.critic_learning_rate}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.95,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.tau": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.05,
            "center": "${algorithm.tau}",
        },
    },
    hyperparameters={
        "": {
            "num_steps": 5_000_000,
            "algorithm": {
                "updates_per_step": 32,
                "gamma": 0.99,
                "tau": 0.005,
            },
            "podracer": {
                "rollout_length": 1,
            },
            "environment": {
                "num_envs": 128,
            },
            "buffer": {
                "max_size": 1_048_576,
                "sample_batch_size": 256,
            },
        },
    },
    curricula={
        "per": {"": {}},
        "ler": {"": {}},
    },
)
