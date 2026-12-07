import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from optax.contrib._muon import MuonDimensionNumbers
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import (FlattenObservation,
                                          RecordEpisodeStatistics, StickyAction)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe
from . import schedules


def make(cfg, *, encoder: str = "conv", sticky_action_prob: float = 0.0, muon: bool = False):
    assert encoder in ("conv", "linear"), f"encoder is conv or linear, not {encoder}"
    linear = encoder == "linear"
    dtype = cfg.network.dtype

    env = environments.make(**cfg.environment)
    if sticky_action_prob:
        env = StickyAction(env, probability=sticky_action_prob)
    if linear:
        env = FlattenObservation(env)
    num_actions = env.action_space().num_actions
    hidden_dim = cfg.cell.features
    env = instantiate(cfg.environment.auto_reset, env)

    torso = instantiate(cfg.stack)

    if linear:
        encoder = [
            lambda obs: obs.astype(jnp.float32),
            nn.Dense(hidden_dim, dtype=dtype),
        ]
    else:
        encoder = [
            lambda obs: obs.astype(jnp.float32),
            nn.Conv(16, (3, 3), padding="VALID", dtype=dtype),
            nn.relu,
            Flatten(start_dim=-3),
            nn.Dense(hidden_dim, dtype=dtype),
            nn.relu,
        ]

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(encoder),
        ),
        torso=torso,
        head=ActorCritic(
            actor=Categorical(nn.Dense(num_actions, dtype=jnp.float32)),
            critic=nn.Dense(1, dtype=jnp.float32),
        ),
    )

    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps,
        passes=cfg.algorithm.update_epochs * cfg.algorithm.num_minibatches,
    )

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.multi_transform(
                {
                    "muon": optax.contrib.muon(
                        learning_rate,
                        muon_weight_dimension_numbers=MuonDimensionNumbers(-2, -1),
                    ),
                    "adam": optax.adam(learning_rate),
                },
                lambda params: jax.tree.map(
                    lambda p: "muon" if p.ndim >= 2 else "adam", params
                ),
            )
            if muon
            else optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "gymnax/minatar",
    hyperparameters={
        "gymnax/minatar": {
            "num_steps": 10_000_000,
            "environment": {
                "num_envs": 512,
            },
            "podracer": {
                "config": {
                    "num_steps": 16,
                },
            },
        },
    },
)
