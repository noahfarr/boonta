import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import orthogonal
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import History, RecordEpisodeStatistics
from boonta.networks import (
    ActorCritic,
    Categorical,
    Embed,
    FeatureExtractor,
    Network,
)

from . import recipe


class MazeEncoder(nn.Module):
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        image = nn.Conv(
            16, (3, 3), padding="VALID", dtype=self.dtype, param_dtype=self.param_dtype
        )(obs["image"].astype(self.dtype or jnp.float32))
        image = nn.relu(image.reshape(*image.shape[:-3], -1))
        direction = jax.nn.one_hot(obs["agent_dir"], 4, dtype=self.dtype or jnp.float32)
        direction = nn.Dense(
            5,
            kernel_init=orthogonal(np.sqrt(2)),
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(direction)
        return jnp.concatenate([image, direction], axis=-1)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    torso,
    stack,
    dtype,
    param_dtype,
    learning_rate: float = 1e-4,
    max_grad_norm: float = 0.5,
    previous_action: bool = False,
    action_embed_dim: int = 16,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    if previous_action:
        env = History(env)
    env = instantiate(environment.auto_reset, env)

    encoder = MazeEncoder(dtype=dtype, param_dtype=param_dtype)
    if previous_action:
        extractor = FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    encoder,
                    nn.Dense(torso.features, dtype=dtype, param_dtype=param_dtype),
                ]
            ),
            action_extractor=Embed(
                num_actions, action_embed_dim, dtype=dtype, param_dtype=param_dtype
            ),
            concatenate=False,
        )
    else:
        extractor = FeatureExtractor(observation_extractor=encoder)

    network = Network(
        feature_extractor=extractor,
        torso=instantiate(stack),
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(
                            32,
                            kernel_init=orthogonal(2.0),
                            dtype=dtype,
                            param_dtype=param_dtype,
                        ),
                        nn.relu,
                        nn.Dense(
                            num_actions,
                            kernel_init=orthogonal(0.01),
                            dtype=jnp.float32,
                            param_dtype=param_dtype,
                        ),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(
                        32,
                        kernel_init=orthogonal(2.0),
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.relu,
                    nn.Dense(
                        1,
                        kernel_init=orthogonal(1.0),
                        dtype=jnp.float32,
                        param_dtype=param_dtype,
                    ),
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

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "recurrent_ppo",
    "dune_sea/maze",
    groups={
        "torso": "lstm",
        "stack": "default",
    },
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 50_000_000,
            "max": 1_000_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 512,
            "max": 8192,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 256,
            "center": "${podracer.rollout_length}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 64,
            "center": "${algorithm.num_minibatches}",
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 8,
            "center": "${algorithm.update_epochs}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.01,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.gae_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.99,
            "center": "${algorithm.gae_lambda}",
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-4,
            "max": 0.3,
            "center": "${algorithm.entropy_coefficient}",
        },
        "algorithm.value_coefficient": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 5.0,
            "center": "${algorithm.value_coefficient}",
        },
        "torso.features": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 512,
            "center": "${torso.features}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 64,
            },
        },
        "dune_sea/maze": {
            "num_steps": 500_000_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "rollout_length": 64,
            },
            "torso": {
                "features": 256,
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 4,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.001,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.98,
                "normalize_advantage": True,
            },
        },
    },
    curricula={
        "plr": {
            "dune_sea/maze": {
                "curriculum": {
                    "replay_probability": 0.8,
                    "temperature": 0.3,
                    "generate_level": {
                        "_target_": "boonta.environments.dune_sea.maze.generator",
                        "height": "${environment.kwargs.height}",
                        "width": "${environment.kwargs.width}",
                        "n_walls": "${environment.kwargs.n_walls}",
                    },
                    "score": {
                        "_target_": "boonta.curricula.plr.maximum_monte_carlo",
                        "_partial_": True,
                    },
                },
            },
        },
        "sgs": {
            "dune_sea/maze": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.dune_sea.maze.generator",
                        "height": "${environment.kwargs.height}",
                        "width": "${environment.kwargs.width}",
                        "n_walls": "${environment.kwargs.n_walls}",
                    },
                },
            },
        },
    },
)
