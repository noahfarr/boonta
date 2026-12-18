import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import NormalizeReward, RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten, RunningNorm
from boonta.optimizers import obgd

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
    if environment.auto_reset is not None:
        env = instantiate(environment.auto_reset, env)

    env = NormalizeReward(env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs.astype(dtype or jnp.float32),
                    Flatten(start_dim=-3),
                    RunningNorm(),
                ]
            ),
        ),
        head=EpsilonGreedy(
            nn.Dense(num_actions, dtype=jnp.float32, param_dtype=param_dtype)
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            obgd(learning_rate),
        ),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "q_lambda",
    ["gymnax/minatar", "gymnasium/minatar"],
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 1,
            },
            "environment": {
                "num_envs": 1,
            },
        },
        "gymnax/minatar": {
            "num_steps": 1_000_000,
        },
    },
)
