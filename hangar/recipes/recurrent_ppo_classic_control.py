import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import (
    ActorCritic,
    Categorical,
    FeatureExtractor,
    Gaussian,
    Network,
)

from . import recipe

WIDTH = 64


class SpreadScale(nn.Module):
    action_dim: int
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            dtype=jnp.float32,
            param_dtype=self.param_dtype,
        )(x)
        scale = self.param(
            "scale",
            constant(float(np.log(np.expm1(1.0 - 1e-3)))),
            (self.action_dim,),
            self.param_dtype,
        )
        return jnp.concatenate([mean, jnp.broadcast_to(scale, mean.shape)], axis=-1)


def trunk(
    output: nn.Module, scale: float, dtype=None, param_dtype=jnp.float32
) -> nn.Sequential:
    return nn.Sequential(
        [
            nn.Dense(
                WIDTH,
                kernel_init=orthogonal(scale),
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            nn.Dense(
                WIDTH,
                kernel_init=orthogonal(scale),
                dtype=dtype,
                param_dtype=param_dtype,
            ),
            nn.relu,
            output,
        ]
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    stack,
    dtype,
    param_dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    space = env.action_space()

    env = instantiate(environment.auto_reset, env)

    if jnp.issubdtype(space.dtype, jnp.integer):
        actor = Categorical(
            trunk(
                nn.Dense(
                    space.num_actions,
                    kernel_init=orthogonal(0.01),
                    dtype=jnp.float32,
                    param_dtype=param_dtype,
                ),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        )
    else:
        (action_dim,) = space.shape
        actor = Gaussian(
            trunk(
                SpreadScale(action_dim, param_dtype=param_dtype),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        )

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(
                        WIDTH,
                        kernel_init=orthogonal(np.sqrt(2)),
                        dtype=dtype,
                        param_dtype=param_dtype,
                    ),
                    nn.relu,
                ]
            )
        ),
        torso=instantiate(stack),
        head=ActorCritic(
            actor=actor,
            critic=trunk(
                nn.Dense(
                    1,
                    kernel_init=orthogonal(1.0),
                    dtype=jnp.float32,
                    param_dtype=param_dtype,
                ),
                2.0,
                dtype=dtype,
                param_dtype=param_dtype,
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
    "recurrent_ppo",
    ["dune_sea/t_maze", "jaxued/acrobot", "jaxued/cartpole", "jaxued/pendulum"],
    groups={
        "cell": "gru",
        "stack": "default",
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
        "jaxued": {
            "num_steps": 57_344_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "rollout_length": 512,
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
            "jaxued": {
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
        "sgs": {
            "jaxued": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.jaxued.control_generator",
                        "env_id": "${environment.env_id}",
                    },
                },
            },
            "jaxued/cartpole": {
                "curriculum": {
                    "success": {
                        "threshold": 475.0,
                    },
                },
            },
            "jaxued/acrobot": {
                "curriculum": {
                    "success": {
                        "threshold": -100.0,
                    },
                },
            },
            "jaxued/pendulum": {
                "curriculum": {
                    "success": {
                        "threshold": -200.0,
                    },
                },
            },
        },
    },
)
