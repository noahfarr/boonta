import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate
from optax.contrib._muon import MuonDimensionNumbers

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.pynes import super_mario_bros
from boonta.environments.wrappers import (LogInfo, RecordEpisodeStatistics,
                                          TransformReward)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


class NatureCNN(nn.Module):
    features: int
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, obs):
        dtype = self.dtype or jnp.float32
        hidden = jnp.moveaxis(obs, -3, -1).astype(dtype) * jnp.asarray(1.0 / 255.0, dtype)
        hidden = nn.relu(nn.Conv(32, (8, 8), strides=(4, 4), padding="VALID", dtype=self.dtype)(hidden))
        hidden = nn.relu(nn.Conv(64, (4, 4), strides=(2, 2), padding="VALID", dtype=self.dtype)(hidden))
        hidden = nn.relu(nn.Conv(64, (3, 3), strides=(1, 1), padding="VALID", dtype=self.dtype)(hidden))
        hidden = hidden.reshape(hidden.shape[:-3] + (-1,))
        return nn.relu(nn.Dense(self.features, dtype=self.dtype)(hidden))


class Memory(nn.Module):
    features: int
    hidden_features: int = 512
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, obs):
        dtype = self.dtype or jnp.float32
        hidden = obs.astype(dtype) * jnp.asarray(1.0 / 255.0, dtype)
        hidden = nn.gelu(nn.Dense(self.hidden_features, dtype=self.dtype)(hidden))
        return nn.gelu(nn.Dense(self.features, dtype=self.dtype)(hidden))


def make(cfg, *, learning_rate: float = 1e-3, max_grad_norm: float = 0.5, weight_decay: float = 0.0, reward_scale: float = 1000.0):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    env = instantiate(cfg.environment.auto_reset, env)

    senses = NatureCNN if cfg.environment.kwargs.pixels else Memory
    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=senses(features=cfg.cell.features, dtype=cfg.dtype)
        ),
        torso=instantiate(cfg.stack),
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions, use_bias=False, dtype=cfg.dtype)),
            critic=nn.Dense(1, use_bias=False, dtype=cfg.dtype),
        ),
    )

    gradient_steps = cfg.num_steps // (cfg.environment.num_envs * cfg.podracer.config.rollout_length) * cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches
    schedule = optax.cosine_decay_schedule(learning_rate, gradient_steps)

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.contrib.muon(
                schedule,
                weight_decay=weight_decay,
                muon_weight_dimension_numbers=lambda params: jax.tree.map(
                    lambda p: MuonDimensionNumbers(-2, -1) if p.ndim >= 2 else None,
                    params,
                ),
            ),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = LogInfo(env, keys=super_mario_bros.KEYS)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = TransformReward(env, fn=lambda reward: reward / reward_scale)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "pynes/super_mario_bros",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 128,
                },
            },
            "environment": {
                "num_envs": 64,
            },
        },
        "pynes/super_mario_bros": {
            "num_steps": 50_000_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "config": {
                    "rollout_length": 64,
                    "mesh": {
                        "count": 1,
                    },
                },
            },
            "num_layers": 1,
            "cell": {
                "features": 256,
                "dtype": "bfloat16",
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 1,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.01,
                "value_coefficient": 0.5,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "normalize_advantage": True,
            },
            "dtype": "bfloat16",
        },
    },
)
