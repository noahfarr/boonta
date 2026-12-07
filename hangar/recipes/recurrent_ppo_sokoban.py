import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate
from optax.contrib._muon import MuonDimensionNumbers

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import RecordEpisodeStatistics, Stagger
from boonta.networks import (SSM, ActorCritic, Categorical, FeatureExtractor,
                             Highway, MinGRUCell, Network, Tower)

from . import recipe

FEATURES = 256


class Board(nn.Module):
    features: int
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, obs):
        grid, clock = obs[..., :2], obs[..., 2:3]
        planes = jax.nn.one_hot(grid.astype(jnp.int32), 7, dtype=self.dtype or jnp.float32)
        planes = planes.reshape(*grid.shape[:-3], *grid.shape[-3:-1], -1)
        planes = jnp.concatenate([planes, clock.astype(planes.dtype) / 120.0], axis=-1)
        hidden = nn.relu(nn.Conv(32, (3, 3), use_bias=False, dtype=self.dtype)(planes))
        hidden = nn.relu(nn.Conv(64, (3, 3), use_bias=False, dtype=self.dtype)(hidden))
        hidden = hidden.reshape(*hidden.shape[:-3], -1)
        return nn.Dense(self.features, use_bias=False, dtype=self.dtype)(hidden)


def make(cfg, *, learning_rate: float = 0.005, max_grad_norm: float = 1.5):
    dtype = cfg.network.dtype
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    env = instantiate(cfg.environment.auto_reset, env)
    env = Stagger(env, spread=120)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Board(features=FEATURES, dtype=dtype),
        ),
        torso=Tower(
            Highway(SSM(MinGRUCell(features=FEATURES, dtype=dtype)), dtype=dtype),
            num_layers=2,
        ),
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions, use_bias=False, dtype=jnp.float32)),
            critic=nn.Dense(1, use_bias=False, dtype=jnp.float32),
        ),
    )

    gradient_steps = cfg.num_steps // (cfg.environment.num_envs * cfg.podracer.config.num_steps) * cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches
    schedule = optax.cosine_decay_schedule(learning_rate, gradient_steps)

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.multi_transform(
                {
                    "muon": optax.contrib.muon(
                        schedule,
                        muon_weight_dimension_numbers=MuonDimensionNumbers(-2, -1),
                    ),
                    "adam": optax.adam(schedule),
                },
                lambda params: jax.tree.map(
                    lambda p: "muon" if p.ndim >= 2 else "adam", params
                ),
            ),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "jumanji/sokoban",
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
        "jumanji/sokoban": {
            "num_steps": 100_000_000,
            "num_epochs": 50,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "config": {
                    "num_steps": 64,
                },
            },
            "network": {
                "dtype": "bfloat16",
            },
            "algorithm": {
                "num_minibatches": 16,
                "update_epochs": 2,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.01,
                "value_coefficient": 2.0,
                "gamma": 0.99,
                "gae_lambda": 0.9,
            },
        },
    },
)
