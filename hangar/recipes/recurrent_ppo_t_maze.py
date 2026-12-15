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
    "dune_sea/t_maze",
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
    },
)
