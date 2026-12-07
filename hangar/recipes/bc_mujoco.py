import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import datasets
from boonta import environments
from boonta.algorithms.bc import BC
from boonta.environments.wrappers import ClipAction, RecordEpisodeStatistics
from boonta.networks import FeatureExtractor, Gaussian, Network

from . import recipe


def make(cfg, *, learning_rate: float = 0.0003):
    env = ClipAction(environments.make(**cfg.environment))
    action_dim, *_ = env.action_space().shape
    if cfg.environment.auto_reset is not None:
        env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(256),
                    nn.relu,
                    nn.Dense(256),
                    nn.relu,
                ]
            ),
        ),
        head=Gaussian(nn.Dense(2 * action_dim)),
    )

    algorithm = BC(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.adam(learning_rate),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordEpisodeStatistics(env)
    return {
        "algorithm": algorithm,
        "environment": env,
        "dataset": datasets.make(**cfg.dataset),
        "pit": pit,
        "lap": lap,
    }


recipe(
    make,
    "bc",
    ["brax/mujoco", "gymnasium/mujoco"],
    podracer="quadinaros",
    hyperparameters={
        "": {
            "environment": {
                "num_envs": 32,
            },
            "num_steps": 256_000_000,
        },
        "gymnasium/mujoco": {
            "environment": {
                "num_envs": 64,
            },
        },
        "brax/mujoco": {
            "environment": {
                "kwargs": {
                    "backend": "mjx",
                },
            },
        },
    },
)
