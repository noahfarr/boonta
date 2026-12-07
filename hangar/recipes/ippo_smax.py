import flax.linen as nn
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordMultiAgentEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


def make(cfg):
    env = environments.make(**cfg.environment)
    num_actions = env.action_space().num_actions
    env = instantiate(cfg.environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [
                    nn.Dense(128),
                    nn.relu,
                    nn.Dense(128),
                    nn.relu,
                ]
            ),
        ),
        head=ActorCritic(
            actor=Categorical(
                nn.vmap(
                    nn.Dense,
                    in_axes=-2,
                    out_axes=-2,
                    variable_axes={"params": None},
                    split_rngs={"params": False},
                )(num_actions)
            ),
            critic=nn.Dense(1),
        ),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=instantiate(cfg.optimizer),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "ippo",
    "jaxmarl/smax",
    hyperparameters={
        "jaxmarl": {
            "num_steps": 20_000_000,
        },
    },
)
