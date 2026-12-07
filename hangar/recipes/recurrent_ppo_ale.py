import flax.linen as nn
import jax.numpy as jnp
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import (RecordEpisodeStatistics,
                                          RecordRestartStatistics)
from boonta.networks import (SSM, ActorCritic, Categorical, FeatureExtractor,
                             Highway, MinGRUCell, Network, Tower)

from . import recipe

FEATURES = 256


class Ram(nn.Module):
    features: int
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, obs):
        hidden = obs.astype(self.dtype or jnp.float32) / 255.0
        hidden = nn.relu(nn.Dense(self.features, use_bias=False, dtype=self.dtype)(hidden))
        return nn.relu(nn.Dense(self.features, use_bias=False, dtype=self.dtype)(hidden))


def make(cfg):
    dtype = cfg.network.dtype
    env = environments.make(
        namespace=cfg.environment.namespace,
        env_id=cfg.environment.env_id,
        kwargs=dict(cfg.environment.kwargs),
    )
    num_actions = env.action_space().num_actions

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Ram(features=FEATURES, dtype=dtype),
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

    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=instantiate(cfg.optimizer),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = RecordRestartStatistics(env)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "ale",
    optimizer="muon",
    schedule="cosine",
    hyperparameters={
        "ale/montezuma": {
            "num_steps": 50_000_000,
            "num_epochs": 50,
            "environment": {
                "num_envs": 128,
            },
            "podracer": {
                "config": {
                    "num_steps": 64,
                    "mesh": {
                        "count": 1,
                    },
                },
            },
            "network": {
                "dtype": "bfloat16",
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.01,
                "value_coefficient": 2.0,
                "gamma": 0.999,
                "gae_lambda": 0.95,
            },
            "lr": 0.005,
            "max_grad_norm": 1.5,
        },
    },
)
