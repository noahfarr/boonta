import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.wrappers import RND
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe


def observation_extractor(dtype=None, param_dtype=jnp.float32):
    return nn.Sequential(
        [
            lambda obs: obs.astype(dtype or jnp.float32),
            nn.Conv(16, (3, 3), padding="VALID", dtype=dtype, param_dtype=param_dtype),
            nn.relu,
            Flatten(start_dim=-3),
            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
            nn.relu,
        ]
    )


def curiosity_network(head, dtype=None, param_dtype=jnp.float32):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=observation_extractor(dtype, param_dtype)
        ),
        head=head,
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    intrinsic_reward,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [lambda obs: obs.astype(dtype or jnp.float32), Flatten(start_dim=-3)]
            ),
        ),
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                        nn.relu,
                        nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                        nn.relu,
                        nn.Dense(
                            num_actions, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                ]
            ),
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    if intrinsic_reward:
        intrinsic_reward = instantiate(intrinsic_reward)
        if intrinsic_reward.func is RND:
            agent = intrinsic_reward(
                algorithm=agent,
                random_network=curiosity_network(
                    nn.Dense(64, dtype=jnp.float32, param_dtype=param_dtype),
                    dtype,
                    param_dtype,
                ),
                predictor_network=curiosity_network(
                    nn.Sequential(
                        [
                            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                            nn.relu,
                            nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                            nn.relu,
                            nn.Dense(64, dtype=jnp.float32, param_dtype=param_dtype),
                        ]
                    ),
                    dtype,
                    param_dtype,
                ),
                critic_network=curiosity_network(
                    nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                    dtype,
                    param_dtype,
                ),
                optimizer=optax.adam(1e-4),
            )
        else:
            raise ValueError(
                f"The PPO MinAtar recipe builds networks for RND, not {intrinsic_reward.func.__name__}."
            )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    ["gymnax/minatar", "gymnasium/minatar"],
    groups={
        "intrinsic_reward": "none",
    },
    search_space={
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 2.5e-5,
            "max": 2.5e-3,
            "center": 2.5e-4,
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-3,
            "max": 3e-1,
            "center": 1e-2,
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "gymnax/minatar": {
            "num_steps": 20_000_000,
        },
        "gymnasium/minatar": {
            "num_steps": 500_000,
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 16,
            },
        },
        "gymnax/minatar/breakout": {
            "recipe": {
                "learning_rate": 2.4e-3,
                "max_grad_norm": 1.5,
            },
            "algorithm": {
                "num_minibatches": 16,
                "update_epochs": 4,
                "clip_coefficient": 0.14,
                "entropy_coefficient": 0.003,
                "gamma": 0.989,
                "gae_lambda": 0.77,
                "normalize_advantage": True,
            },
            "environment": {
                "num_envs": 8192,
            },
        },
    },
)
