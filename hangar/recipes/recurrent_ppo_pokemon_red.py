import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate
from optax.contrib._muon import MuonDimensionNumbers

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.peanut_gb import pokemon_red
from boonta.environments.wrappers import (LogInfo, RecordEpisodeStatistics,
                                          Stagger, TimeLimit)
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


class Senses(nn.Module):
    features: int
    tiles: int = 128
    vectors: int = 128
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, obs):
        seen = NatureCNN(self.tiles, dtype=self.dtype)(obs["tiles"])
        image = NatureCNN(self.features, dtype=self.dtype)(obs["image"])
        senses = [image, seen]
        for name in ("flags", "vitals"):
            held = obs[name].astype(self.dtype or jnp.float32)
            senses.append(nn.relu(nn.Dense(self.vectors, dtype=self.dtype)(held)))
        return jnp.concatenate(senses, axis=-1)


def make(cfg, *, learning_rate: float = 5e-3, max_grad_norm: float = 0.5, weight_decay: float = 0.01):
    env = environments.make(**cfg.environment)
    time_limit = env.time_limit()
    env = TimeLimit(env, time_limit)
    num_actions = env.action_space().num_actions
    env = instantiate(cfg.environment.auto_reset, env)
    env = Stagger(env, spread=time_limit)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Senses(features=cfg.cell.features, dtype=cfg.dtype)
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
    env = LogInfo(env, keys=pokemon_red.KEYS)
    env = pokemon_red.LogFlags(env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "peanut_gb/pokemon_red",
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
        "peanut_gb/pokemon_red": {
            "num_steps": 1_000_000_000,
            "num_epochs": 635,
            "environment": {
                "num_envs": 1024,
            },
            "podracer": {
                "config": {
                    "rollout_length": 128,
                    "mesh": {
                        "count": 1,
                    },
                },
            },
            "cell": {
                "features": 256,
                "dtype": "bfloat16",
            },
            "algorithm": {
                "num_minibatches": 16,
                "update_epochs": 1,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.00025,
                "value_coefficient": 0.5,
                "gamma": 0.999,
                "gae_lambda": 0.95,
                "normalize_advantage": False,
            },
            "dtype": "bfloat16",
        },
    },
)
