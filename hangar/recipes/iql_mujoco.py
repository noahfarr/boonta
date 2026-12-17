import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import datasets, environments
from boonta.environments.wrappers import ClipAction, RecordEpisodeStatistics
from boonta.networks import FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity
from boonta.utils import log_schedule

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dataset,
    num_steps,
    dtype,
    param_dtype,
    actor_learning_rate: float = 0.0003,
    critic_learning_rate: float = 0.0003,
    value_learning_rate: float = 0.0003,
):
    env = ClipAction(environments.make(**environment))
    action_dim, *_ = env.action_space().shape
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=Gaussian(
            nn.Sequential(
                [
                    nn.Dense(
                        2 * action_dim, dtype=jnp.float32, param_dtype=param_dtype
                    ),
                    lambda x: jnp.concatenate(
                        [jnp.tanh(x[..., :action_dim]), x[..., action_dim:]], axis=-1
                    ),
                ]
            )
        ),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(),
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
                nn.relu,
                nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                nn.relu,
                nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
            ]
        ),
    )

    value = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
    )

    agent = instantiate(algorithm)(
        actor=actor,
        critic=critic,
        value=value,
        actor_optimizer=optax.adam(
            log_schedule(
                optax.cosine_decay_schedule(
                    actor_learning_rate, num_steps // algorithm.batch_size
                ),
                "actor/learning_rate",
            )
        ),
        critic_optimizer=optax.adam(critic_learning_rate),
        value_optimizer=optax.adam(value_learning_rate),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {
        "algorithm": agent,
        "environment": env,
        "dataset": datasets.make(**dataset),
        "pit": pit,
    }


recipe(
    make,
    "iql",
    ["brax/mujoco", "gymnasium/mujoco"],
    podracer="quadinaros",
    search_space={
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
        "recipe.value_learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 0.003,
            "center": "${recipe.value_learning_rate}",
        },
        "algorithm.batch_size": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
            "center": "${algorithm.batch_size}",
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
        "algorithm.expectile": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.95,
            "center": "${algorithm.expectile}",
        },
        "algorithm.beta": {
            "distribution": "log_normal",
            "min": 0.3,
            "max": 30.0,
            "center": "${algorithm.beta}",
        },
    },
    hyperparameters={
        "": {
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "num_updates": 64,
            },
            "num_steps": 256_000_000,
        },
        "gymnasium/mujoco": {
            "environment": {
                "num_envs": 64,
            },
        },
        "brax/mujoco": {
            "environment": {
                "kwargs": {
                    "backend": "mjx",
                },
            },
        },
        "brax/mujoco/halfcheetah": {
            "algorithm": {
                "reward_scale": 0.06,
                "beta": 1.0,
            },
        },
        "brax/mujoco/hopper": {
            "algorithm": {
                "reward_scale": 0.2512,
            },
        },
        "brax/mujoco/walker2d": {
            "algorithm": {
                "reward_scale": 0.2321,
            },
        },
        "gymnasium/mujoco/halfcheetah": {
            "algorithm": {
                "reward_scale": 0.06,
                "beta": 1.0,
            },
        },
        "gymnasium/mujoco/hopper": {
            "algorithm": {
                "reward_scale": 0.2512,
            },
        },
        "gymnasium/mujoco/walker2d": {
            "algorithm": {
                "reward_scale": 0.2321,
            },
        },
    },
)
