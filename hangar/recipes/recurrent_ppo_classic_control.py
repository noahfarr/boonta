import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import (ActorCritic, Categorical, FeatureExtractor,
                             Gaussian, Network)

from . import recipe

WIDTH = 64


class SpreadScale(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x):
        mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01))(x)
        scale = self.param(
            "scale", constant(float(np.log(np.expm1(1.0 - 1e-3)))), (self.action_dim,)
        )
        return jnp.concatenate([mean, jnp.broadcast_to(scale, mean.shape)], axis=-1)


def trunk(output: nn.Module, scale: float) -> nn.Sequential:
    return nn.Sequential(
        [
            nn.Dense(WIDTH, kernel_init=orthogonal(scale)),
            nn.relu,
            nn.Dense(WIDTH, kernel_init=orthogonal(scale)),
            nn.relu,
            output,
        ]
    )


def make(cfg, *, learning_rate: float = 0.00025, max_grad_norm: float = 0.5):
    env = environments.make(**cfg.environment)
    space = env.action_space()

    env = instantiate(cfg.environment.auto_reset, env)

    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(
            trunk(nn.Dense(space.num_actions, kernel_init=orthogonal(0.01)), 2.0)
        )
    else:
        (action_dim,) = space.shape
        actor = Gaussian(trunk(SpreadScale(action_dim), 2.0))

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [nn.Dense(WIDTH, kernel_init=orthogonal(np.sqrt(2))), nn.relu]
            )
        ),
        torso=instantiate(cfg.stack),
        head=ActorCritic(
            actor=actor,
            critic=trunk(nn.Dense(1, kernel_init=orthogonal(1.0)), 2.0),
        ),
    )

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    ["dune_sea/t_maze", "jaxued/acrobot", "jaxued/cartpole", "jaxued/pendulum"],
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "num_steps": 128,
                },
            },
            "environment": {
                "num_envs": 64,
            },
        },
        "jaxued/acrobot": {
            "num_steps": 57_344_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "config": {
                    "num_steps": 512,
                },
            },
            "cell": {
                "_target_": "flax.linen.GRUCell",
                "features": 256,
            },
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.001,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.98,
                "normalize_advantage": True,
            },
            "recipe": {
                "learning_rate": 0.00025,
                "max_grad_norm": 0.5,
            },
        },
        "jaxued/cartpole": {
            "num_steps": 57_344_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "config": {
                    "num_steps": 512,
                },
            },
            "cell": {
                "_target_": "flax.linen.GRUCell",
                "features": 256,
            },
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.001,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.98,
                "normalize_advantage": True,
            },
            "recipe": {
                "learning_rate": 0.00025,
                "max_grad_norm": 0.5,
            },
        },
        "jaxued/pendulum": {
            "num_steps": 57_344_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "config": {
                    "num_steps": 512,
                },
            },
            "cell": {
                "_target_": "flax.linen.GRUCell",
                "features": 256,
            },
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.001,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.98,
                "normalize_advantage": True,
            },
            "recipe": {
                "learning_rate": 0.00025,
                "max_grad_norm": 0.5,
            },
        },
    },
    curricula={
        "plr": {
            "jaxued/acrobot": {
                "curriculum": {
                    "replay_probability": 0.8,
                    "temperature": 0.3,
                    "generate_level": {
                        "_target_": "boonta.environments.jaxued.control_generator",
                        "env_id": "${environment.env_id}",
                    },
                    "score": {
                        "_target_": "boonta.curricula.plr.maximum_monte_carlo",
                        "_partial_": True,
                    },
                },
            },
            "jaxued/cartpole": {
                "curriculum": {
                    "replay_probability": 0.8,
                    "temperature": 0.3,
                    "generate_level": {
                        "_target_": "boonta.environments.jaxued.control_generator",
                        "env_id": "${environment.env_id}",
                    },
                    "score": {
                        "_target_": "boonta.curricula.plr.maximum_monte_carlo",
                        "_partial_": True,
                    },
                },
            },
            "jaxued/pendulum": {
                "curriculum": {
                    "replay_probability": 0.8,
                    "temperature": 0.3,
                    "generate_level": {
                        "_target_": "boonta.environments.jaxued.control_generator",
                        "env_id": "${environment.env_id}",
                    },
                    "score": {
                        "_target_": "boonta.curricula.plr.maximum_monte_carlo",
                        "_partial_": True,
                    },
                },
            },
        },
    },
)
