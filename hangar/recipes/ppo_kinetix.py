import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dtype,
    param_dtype,
    learning_rate: float = 5e-5,
    max_grad_norm: float = 1.0,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    network = Network(
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(
                            num_actions, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(256, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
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

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "kinetix",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "kinetix": {
            "num_steps": 10_737_418_240,
            "algorithm": {
                "num_minibatches": 32,
                "update_epochs": 8,
                "clip_coefficient": 0.2,
                "entropy_coefficient": 0.01,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.9,
            },
            "podracer": {
                "rollout_length": 64,
            },
            "environment": {
                "num_envs": 2048,
                "kwargs": {
                    "action_type": "discrete",
                    "observation_type": "symbolic_flat",
                },
            },
        },
    },
    curricula={
        "plr": {
            "kinetix": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.kinetix.level_sampler",
                    },
                },
            },
        },
        "sgs": {
            "kinetix": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.kinetix.level_sampler",
                    },
                    "success": {
                        "_target_": "boonta.curricula.sgs.info_flag",
                        "_partial_": True,
                        "key": "GoalR",
                    },
                },
            },
        },
    },
)
