import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import orthogonal
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import RecordEpisodeStatistics
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import recipe


class MazeEncoder(nn.Module):
    @nn.compact
    def __call__(self, obs):
        image = nn.Conv(16, (3, 3), padding="VALID")(obs["image"].astype(jnp.float32))
        image = nn.relu(image.reshape(*image.shape[:-3], -1))
        direction = jax.nn.one_hot(obs["agent_dir"], 4)
        direction = nn.Dense(5, kernel_init=orthogonal(np.sqrt(2)))(direction)
        return jnp.concatenate([image, direction], axis=-1)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    stack,
    learning_rate: float = 1e-4,
    max_grad_norm: float = 0.5,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=MazeEncoder()),
        torso=instantiate(stack),
        head=ActorCritic(
            actor=Categorical(
                nn.Sequential(
                    [
                        nn.Dense(32, kernel_init=orthogonal(2.0)),
                        nn.relu,
                        nn.Dense(num_actions, kernel_init=orthogonal(0.01)),
                    ]
                )
            ),
            critic=nn.Sequential(
                [
                    nn.Dense(32, kernel_init=orthogonal(2.0)),
                    nn.relu,
                    nn.Dense(1, kernel_init=orthogonal(1.0)),
                ]
            ),
        ),
    )

    agent = RecurrentPPO(
        cfg=instantiate(algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


recipe(
    make,
    "recurrent_ppo",
    "jaxued/maze",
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
        "jaxued/maze": {
            "num_steps": 245_760_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "config": {
                    "rollout_length": 256,
                },
            },
            "cell": {
                "_target_": "flax.linen.OptimizedLSTMCell",
                "features": 256,
            },
            "algorithm": {
                "num_minibatches": 1,
                "update_epochs": 5,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.001,
                "value_coefficient": 0.5,
                "gamma": 0.995,
                "gae_lambda": 0.98,
                "normalize_advantage": True,
            },
        },
    },
    curricula={
        "plr": {
            "jaxued/maze": {
                "curriculum": {
                    "replay_probability": 0.8,
                    "temperature": 0.3,
                    "generate_level": {
                        "_target_": "boonta.environments.jaxued.maze_generator",
                        "height": "${environment.kwargs.height}",
                        "width": "${environment.kwargs.width}",
                        "n_walls": "${environment.kwargs.n_walls}",
                    },
                    "score": {
                        "_target_": "boonta.curricula.plr.maximum_monte_carlo",
                        "_partial_": True,
                    },
                },
            },
        },
    },
)
