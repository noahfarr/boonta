import operator

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate
from optax.contrib._muon import MuonDimensionNumbers

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordEpisodeStatistics, TimeLimit, TransformReward
from boonta.networks import ActorCritic, Categorical, Network

from . import recipe

MASKED_LOGIT = -1e9


class Board(nn.Module):
    """PufferLib's 2048 encoder: the 16 tile exponents as floats into one linear layer without bias,
    followed here by dense layers instead of PufferLib's MinGRU stack."""

    features: int = 256
    layers: int = 2

    @nn.compact
    def __call__(self, obs, action=None, reward=None, done=None, **kwargs):
        board = obs["board"]
        state = board.reshape(*board.shape[:-2], -1).astype(jnp.float32)
        state = nn.Dense(self.features, use_bias=False)(state)
        for _ in range(self.layers):
            state = nn.relu(nn.Dense(self.features, use_bias=False)(state))
        return {"state": state, "mask": obs["mask"]}


class Masked(nn.Module):
    num_actions: int

    @nn.compact
    def __call__(self, x):
        logits = nn.Dense(self.num_actions, use_bias=False)(x["state"])
        return jnp.where(x["mask"], logits, MASKED_LOGIT)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    num_steps,
    podracer,
    learning_rate: float = 0.00208,
    beta: float = 0.984,
    max_grad_norm: float = 0.8,
    features: int = 256,
    layers: int = 2,
    time_limit: int = 10_000,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    # Jumanji pays the value of every merged tile, which grows to thousands. A merge into 2**k pays
    # about k after log2, close to PufferLib's slowly growing per-merge rewards.
    env = TransformReward(env, lambda reward: jnp.log2(1.0 + reward))
    # Jumanji's 2048 runs until the board locks; evaluation needs a longest episode, so long games
    # are truncated.
    env = TimeLimit(env, time_limit=time_limit)
    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=Board(features=features, layers=layers),
        head=ActorCritic(
            actor=Categorical(Masked(num_actions)),
            critic=nn.Sequential([operator.itemgetter("state"), nn.Dense(1, use_bias=False)]),
        ),
    )

    batch_size = environment.num_envs * podracer.config.rollout_length
    schedule = optax.cosine_decay_schedule(
        learning_rate,
        num_steps // batch_size * algorithm.update_epochs * algorithm.num_minibatches,
    )
    agent = PPO(
        cfg=instantiate(algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.contrib.muon(
                schedule,
                beta=beta,
                muon_weight_dimension_numbers=lambda params: jax.tree.map(
                    lambda p: MuonDimensionNumbers(-2, -1) if p.ndim >= 2 else None,
                    params,
                ),
            ),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ppo",
    "jumanji/game_2048",
    # PufferLib's tuned 2048 settings (config/g2048.ini), as the psr branch carried them over to
    # feedforward PPO; its runs used 20M steps.
    hyperparameters={
        "": {
            "num_steps": 20_000_000,
            "podracer": {
                "config": {
                    "rollout_length": 64,
                },
            },
            "environment": {
                "num_envs": 4096,
            },
            "algorithm": {
                "num_minibatches": 4,
                "update_epochs": 1,
                "clip_coefficient": 0.1,
                "clip_value_loss": True,
                "entropy_coefficient": 0.023,
                "value_coefficient": 0.82,
                "gamma": 0.9956,
                "gae_lambda": 0.859,
                "normalize_advantage": True,
            },
        },
    },
    curricula={
        "usr": {"jumanji/game_2048": {}},
        "psr": {"jumanji/game_2048": {}},
    },
)
