import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten
from boonta.utils import log_schedule

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    cell,
    stack,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 0.0005,
    max_grad_norm: float = 10.0,
    exploration_start: float = 1.0,
    exploration_end: float = 0.01,
    exploration_fraction: float = 0.2,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    hidden_dim = cell.features
    env = instantiate(environment.auto_reset, env)

    epsilon_schedule = log_schedule(
        optax.linear_schedule(
            exploration_start,
            exploration_end,
            int(num_steps * exploration_fraction),
        ),
        "exploration/epsilon",
    )

    torso = instantiate(stack)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs.astype(dtype or jnp.float32),
                    nn.Conv(
                        16,
                        (3, 3),
                        padding="VALID",
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(hidden_dim, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        torso=torso,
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

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_dqn",
    "gymnax/minatar",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 1,
            },
            "environment": {
                "num_envs": 128,
            },
            "buffer": {
                "max_size": 262_144,
            },
        },
        "gymnax/minatar": {
            "num_steps": 10_000_000,
        },
    },
)
