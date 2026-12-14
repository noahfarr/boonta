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
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    network = Network(
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                        nn.tanh,
                        nn.Dense(
                            num_actions, dtype=jnp.float32, param_dtype=param_dtype
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
                    nn.tanh,
                    nn.Dense(64, dtype=dtype, param_dtype=param_dtype),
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
    "gymnax/classic_control",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "gymnax/classic_control": {
            "num_steps": 20_000_000,
            "algorithm": {
                "gae_lambda": 0.95,
                "num_minibatches": 8,
                "update_epochs": 4,
                "normalize_advantage": True,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.0,
            },
            "podracer": {
                "rollout_length": 32,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
    },
)
