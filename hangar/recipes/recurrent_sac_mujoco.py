import flax.linen as nn
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_sac import RecurrentSAC
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity, Parameter

from . import recipe


def make(
    *,
    environment,
    algorithm,
    curriculum,
    buffer,
    stack,
    actor_learning_rate: float = 0.0006,
    critic_learning_rate: float = 0.0006,
    alpha_learning_rate: float = 0.0006,
):
    env = environments.make(**environment)
    action_dim, *_ = env.action_space().shape
    env = instantiate(environment.auto_reset, env)

    actor = Network(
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
        torso=instantiate(stack),
        head=SquashedGaussian(nn.Dense(2 * action_dim)),
    )

    critic = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(),
            action_extractor=Identity(),
        ),
        torso=instantiate(stack),
        head=nn.vmap(
            nn.Sequential,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=2,
        )(
            [
                nn.Dense(256),
                nn.relu,
                nn.Dense(256),
                nn.relu,
                nn.Dense(1),
            ]
        ),
    )

    agent = RecurrentSAC(
        cfg=instantiate(algorithm, target_entropy=-float(action_dim)),
        actor=actor,
        critic=critic,
        alpha=Parameter(),
        buffer=instantiate(buffer),
        actor_optimizer=optax.adam(actor_learning_rate),
        critic_optimizer=optax.adam(critic_learning_rate),
        alpha_optimizer=optax.adam(alpha_learning_rate),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_sac",
    "brax/mujoco",
    groups={
        "cell": "min_gru",
        "stack": "default",
    },
    hyperparameters={
        "": {
            "podracer": {
                "config": {
                    "rollout_length": 1,
                },
            },
            "environment": {
                "num_envs": 128,
            },
            "buffer": {
                "max_size": 1_048_576,
            },
        },
    },
)
