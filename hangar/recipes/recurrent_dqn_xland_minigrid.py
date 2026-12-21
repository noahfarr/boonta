import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import Embed, EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten
from boonta.utils import log_schedule

from . import recipe


class Grid(nn.Module):
    features: int
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        grid = obs.astype(jnp.int32)
        tiles = Embed(
            num_embeddings=32,
            features=16,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(grid[..., 0])
        colors = Embed(
            num_embeddings=32,
            features=16,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(grid[..., 1])
        hidden = jnp.concatenate([tiles, colors], axis=-1)
        hidden = nn.Conv(
            32,
            (2, 2),
            padding="VALID",
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(hidden)
        hidden = nn.relu(
            nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype)(hidden)
        )
        hidden = nn.Conv(
            64,
            (2, 2),
            padding="VALID",
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(hidden)
        hidden = nn.relu(
            nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype)(hidden)
        )
        hidden = Flatten(start_dim=-3)(hidden)
        hidden = nn.Dense(
            self.features, dtype=self.dtype, param_dtype=self.param_dtype
        )(hidden)
        return nn.relu(
            nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype)(hidden)
        )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    torso,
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
    hidden_dim = torso.features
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

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "recurrent_dqn",
    "xland_minigrid",
    groups={
        "torso": "gru",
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
            "min": 64,
            "max": 1024,
            "center": "${environment.num_envs}",
        },
        "algorithm.updates_per_step": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 16,
            "center": "${algorithm.updates_per_step}",
        },
        "buffer.sample_batch_size": {
            "distribution": "uniform_pow2",
            "min": 32,
            "max": 512,
            "center": "${buffer.sample_batch_size}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.5,
            "max": 50.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.tau": {
            "distribution": "log_normal",
            "min": 5e-4,
            "max": 0.1,
            "center": "${algorithm.tau}",
        },
        "recipe.exploration_end": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.1,
            "center": "${recipe.exploration_end}",
        },
        "recipe.exploration_fraction": {
            "distribution": "log_normal",
            "min": 0.01,
            "max": 0.5,
            "center": "${recipe.exploration_fraction}",
        },
        "buffer.sample_sequence_length": {
            "distribution": "uniform_pow2",
            "min": 8,
            "max": 64,
            "center": "${buffer.sample_sequence_length}",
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
            "torso": {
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
            "search_space": {
                "num_steps": {
                    "distribution": "log_normal",
                    "min": 500_000,
                    "max": 10_000_000,
                },
            },
            "num_steps": 20_000_000,
        },
        "xland_minigrid/xland_minigrid": {
            "num_steps": 1_000_000_000,
        },
    },
)
