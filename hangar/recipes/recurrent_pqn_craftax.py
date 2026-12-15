import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.utils import log_schedule

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    cell,
    stack,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 0.0003,
    max_grad_norm: float = 10.0,
    exploration_start: float = 1.0,
    exploration_end: float = 0.005,
    exploration_fraction: float = 0.1,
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
    gradient_steps = max(
        num_steps
        // (environment.num_envs * podracer.rollout_length)
        * algorithm.update_epochs
        * algorithm.num_minibatches,
        1,
    )
    schedule = log_schedule(
        optax.linear_schedule(learning_rate, 0.0, gradient_steps),
        "optimizer/learning_rate",
    )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(512, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(hidden_dim, dtype=dtype, param_dtype=param_dtype),
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        torso=instantiate(stack),
        head=EpsilonGreedy(
            nn.Sequential(
                [
                    nn.LayerNorm(dtype=dtype, param_dtype=param_dtype),
                    nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype),
                ]
            )
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        exploration_schedule=epsilon_schedule,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(schedule),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_pqn",
    "craftax",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "num_steps": 1_000_000_000,
            "cell": {
                "features": 512,
            },
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 4,
                "gamma": 0.99,
                "q_lambda": 0.5,
            },
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 1024,
            },
        },
    },
)
