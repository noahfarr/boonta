import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_dqn import RecurrentDQN
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import EpsilonGreedy, FeatureExtractor, Network
from boonta.networks.layers import Flatten

from . import recipe


def make(cfg, *, learning_rate: float = 0.0005, max_gradient_norm: float = 10.0):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    hidden_dim = cfg.cell.features
    env = instantiate(cfg.environment.auto_reset, env)

    epsilon_schedule = optax.linear_schedule(
        cfg.exploration.start,
        cfg.exploration.end,
        int(cfg.num_steps * cfg.exploration.fraction),
    )

    torso = instantiate(cfg.stack)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    lambda obs: obs.astype(jnp.float32),
                    nn.Conv(16, (3, 3), padding="VALID"),
                    nn.LayerNorm(),
                    nn.relu,
                    Flatten(start_dim=-3),
                    nn.Dense(hidden_dim),
                    nn.LayerNorm(),
                    nn.relu,
                ]
            ),
        ),
        torso=torso,
        head=EpsilonGreedy(nn.Dense(num_actions)),
    )

    algorithm = RecurrentDQN(
        cfg=instantiate(cfg.algorithm),
        network=network,
        exploration_schedule=epsilon_schedule,
        buffer=instantiate(cfg.buffer),
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_gradient_norm),
            optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_dqn",
    "gymnax/minatar",
    groups={
        "cell": "gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "num_steps": 1,
                },
            },
            "environment": {
                "num_envs": 128,
            },
            "replay": {
                "capacity": 262_144,
            },
            "exploration": {
                "start": 1.0,
                "end": 0.01,
                "fraction": 0.2,
            },
        },
        "gymnax/minatar": {
            "num_steps": 10_000_000,
        },
    },
)
