from functools import partial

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


class Grid(nn.Module):
    features: int
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        embed = partial(
            nn.Embed,
            num_embeddings=32,
            features=16,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )
        conv = partial(
            nn.Conv,
            padding="VALID",
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )
        norm = partial(nn.LayerNorm, dtype=self.dtype, param_dtype=self.param_dtype)

        grid = obs.astype(jnp.int32)
        hidden = jnp.concatenate(
            [embed()(grid[..., 0]), embed()(grid[..., 1])], axis=-1
        )
        hidden = nn.relu(norm()(conv(32, (2, 2))(hidden)))
        hidden = nn.relu(norm()(conv(64, (2, 2))(hidden)))
        hidden = Flatten(start_dim=-3)(hidden)
        return nn.relu(
            norm()(
                nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype)(
                    hidden
                )
            )
        )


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
    learning_rate: float = 0.0003,
    max_grad_norm: float = 10.0,
    exploration_start: float = 1.0,
    exploration_end: float = 0.01,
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

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Grid(
                features=hidden_dim, dtype=dtype, param_dtype=param_dtype
            ),
        ),
        torso=instantiate(stack),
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
    "xland_minigrid",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "cell": {
                "features": 256,
            },
            "algorithm": {
                "updates_per_step": 4,
                "gamma": 0.99,
                "tau": 0.005,
            },
            "podracer": {
                "rollout_length": 1,
            },
            "environment": {
                "num_envs": 256,
            },
            "buffer": {
                "max_size": 524_288,
                "sample_batch_size": 128,
                "sample_sequence_length": 32,
            },
        },
        "xland_minigrid/minigrid": {
            "num_steps": 20_000_000,
        },
        "xland_minigrid/xland_minigrid": {
            "num_steps": 1_000_000_000,
        },
    },
)
