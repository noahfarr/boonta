"""FastTD3 on the black-box air hockey task, optionally under the rules' penalties through TCO.

Raw actions are mapped onto the challenge's bounds, each seat sees its centralized observation,
and both seats play the same policy.
"""

import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.wrappers import TCO
from boonta.environments.wrappers import (
    LogInfo,
    RecordEpisodeStatistics,
    TransformReward,
)
from boonta.networks import FeatureExtractor, Network, SquashedDeterministic
from boonta.networks.layers import Identity, RunningNorm

from . import recipe
from .air_hockey import BLOCK, OBSERVATION, PENALTY_WEIGHTS, Centralized, RawActions


def tower(width, layers, dtype, param_dtype):
    return [
        layer
        for _ in range(layers)
        for layer in (
            nn.Dense(width, dtype=dtype, param_dtype=param_dtype),
            nn.RMSNorm(dtype=dtype, param_dtype=param_dtype),
            nn.swish,
        )
    ]


def twin_critic(width, layers, outputs, dtype, param_dtype):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=RunningNorm(), action_extractor=Identity()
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
                *tower(width, layers, dtype, param_dtype),
                nn.Dense(outputs, dtype=jnp.float32, param_dtype=param_dtype),
            ]
        ),
    )


def _optimizer(learning_rate, max_grad_norm, weight_decay):
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adamw(learning_rate, weight_decay=weight_decay),
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    dtype,
    param_dtype,
    width: int = 512,
    critic_width: int = 512,
    layers: int = 3,
    weight_decay: float = 0.0,
    actor_learning_rate: float = 3e-4,
    critic_learning_rate: float = 1e-3,
    max_grad_norm: float = 10.0,
    game_reward: float = 1.0,
    constrained: bool = False,
    renewal: bool = True,
    points: float = 1.0,
    initial_price: float = 0.05,
    min_price: float = 1e-4,
    max_price: float = 20.0,
    price_rate: float = 0.005,
    target_temperature: float = 0.0,
    cost_updates_per_step: int = 8,
    cost_tau: float = 0.125,
):
    env = environments.make(**environment)
    _, action_dim = env.action_space().shape

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs[..., :OBSERVATION],
                    RunningNorm(),
                    *tower(width, layers, dtype, param_dtype),
                ]
            )
        ),
        head=SquashedDeterministic(
            nn.Dense(
                action_dim,
                dtype=jnp.float32,
                param_dtype=param_dtype,
                kernel_init=nn.initializers.normal(0.01),
            )
        ),
    )

    agent = instantiate(algorithm)(
        actor=actor,
        critic=twin_critic(
            critic_width, layers, algorithm.num_atoms, dtype, param_dtype
        ),
        buffer=instantiate(buffer),
        actor_optimizer=_optimizer(actor_learning_rate, max_grad_norm, weight_decay),
        critic_optimizer=_optimizer(critic_learning_rate, max_grad_norm, weight_decay),
    )
    if constrained:
        budget = points if renewal else points / BLOCK
        price_optimizer = optax.chain(
            optax.scale(1.0 / max(budget, 1e-4)),
            optax.sgd(price_rate),
        )
        cost_kwargs = (
            {
                "cost": lambda trajectory: trajectory.timesteps.info["violations"][1:],
                "critic_network": twin_critic(
                    critic_width,
                    layers,
                    2 * len(PENALTY_WEIGHTS),
                    dtype,
                    param_dtype,
                ),
                "renewal_block": BLOCK,
                "channel_weights": PENALTY_WEIGHTS,
            }
            if renewal
            else {
                # each rule broken during a step costs its penalty weight
                "cost": lambda trajectory: jnp.sum(
                    (trajectory.timesteps.info["violations"][1:] > 0.0)
                    * jnp.asarray(PENALTY_WEIGHTS),
                    axis=-1,
                ),
                "critic_network": twin_critic(
                    critic_width, layers, 1, dtype, param_dtype
                ),
            }
        )
        agent = TCO(
            agent,
            budget=budget,
            initial_price=initial_price,
            min_price=min_price,
            max_price=max_price,
            price_optimizer=price_optimizer,
            target_temperature=target_temperature,
            optimizer=_optimizer(critic_learning_rate, max_grad_norm, weight_decay),
            gamma=algorithm.gamma,
            tau=cost_tau,
            updates_per_step=cost_updates_per_step,
            # the cost critic learns one transition at a time
            buffer=instantiate(
                buffer,
                sample_sequence_length=2,
                min_length_time_axis=max(
                    2, buffer.sample_batch_size // environment.num_envs
                ),
            ),
            **cost_kwargs,
        )

    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = TransformReward(env, lambda reward: game_reward * reward)
    env = LogInfo(env, keys=("reach",))
    env = Centralized(RawActions(env), renewal)

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "fast_td3",
    "air_hockey",
    hyperparameters={
        "": {
            "algorithm": {
                "updates_per_step": 8,
                "gamma": 0.997,
                "tau": 0.125,
                "std_max": 0.6,
                "pink_octaves": 5,
                "log_uniform_noise": True,
                "vmin": -1.2,
                "vmax": 1.2,
                "cdq": False,
            },
            "podracer": {"rollout_length": 4},
            "environment": {
                "num_envs": 2048,
                "kwargs": {"every_fault": True, "exact_cost": False},
            },
            "buffer": {
                "max_size": 1_048_576,
                "sample_batch_size": 4096,
                # eleven timesteps hold the ten transitions of an n-step return
                "sample_sequence_length": 11,
                "min_length_time_axis": "${eval:'max(${buffer.sample_sequence_length}, ${buffer.sample_batch_size} // ${environment.num_envs})'}",
            },
            "num_steps": 50_000_000,
            "num_artifacts": 25,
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
