import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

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
    num_agents, *_ = env.action_space().shape
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=nn.vmap(
            nn.Dense,
            in_axes=-2,
            out_axes=-2,
            variable_axes={"params": None},
            split_rngs={"params": False},
        )(num_actions, dtype=jnp.float32, param_dtype=param_dtype),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    Flatten(start_dim=-2),
                    nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                    nn.Dense(128, dtype=dtype, param_dtype=param_dtype),
                    nn.relu,
                ]
            ),
        ),
        head=nn.Sequential(
            [
                nn.Dense(1, dtype=jnp.float32, param_dtype=param_dtype),
                lambda value: jnp.broadcast_to(
                    value[..., None, :], (*value.shape[:-1], num_agents, 1)
                ),
            ]
        ),
    )

    agent = instantiate(algorithm)(
        network=ActorCritic(actor=Categorical(actor), critic=critic),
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
    "mappo",
    "jaxmarl/smax",
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 16,
            },
            "environment": {
                "num_envs": 4096,
            },
        },
        "jaxmarl": {
            "num_steps": 20_000_000,
        },
    },
)
