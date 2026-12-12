import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.wrappers import RecordEpisodeStatistics, TransformReward
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network

from . import ARCHIVE_AUTO_RESET, recipe

FLOOR, PLAYER, GHOSTS, POWER_UPS, PELLETS, SCARED = range(6)


def centred(planes, radius: int):
    rows, columns, _ = planes.shape
    where = jnp.argmax(planes[..., PLAYER].reshape(-1))
    row, column = where // columns, where % columns
    shifted = jnp.roll(planes, (rows // 2 - row, columns // 2 - column), axis=(0, 1))
    return shifted[
        rows // 2 - radius : rows // 2 + radius + 1,
        columns // 2 - radius : columns // 2 + radius + 1,
    ]


class Egocentric(nn.Module):

    floor: tuple
    features: int = 256
    radius: int = 7

    @nn.compact
    def __call__(self, obs):
        planes = obs.astype(jnp.float32)
        lead = planes.shape[:-3]
        flat = planes.reshape((-1, *planes.shape[-3:]))
        cells = flat.reshape((flat.shape[0], -1, flat.shape[-1]))[:, jnp.asarray(self.floor)]
        board = cells[..., [PLAYER, GHOSTS, POWER_UPS, PELLETS]].reshape((flat.shape[0], -1))
        local = jax.vmap(lambda board: centred(board, self.radius))(flat)[
            ..., [FLOOR, GHOSTS, POWER_UPS, PELLETS]
        ]
        scared = flat[:, 0, 0, SCARED : SCARED + 1]

        def layer(inputs):
            return nn.relu(nn.Dense(self.features)(inputs))

        board = layer(board)
        local = layer(local.reshape((local.shape[0], -1)))
        hidden = layer(jnp.concatenate([board, local, scared], axis=-1))
        return hidden.reshape((*lead, self.features))


def walkable(env) -> tuple:
    _, timestep = env.init(jax.random.key(0))
    return tuple(int(cell) for cell in np.flatnonzero(np.asarray(timestep.obs)[..., FLOOR]))


def make(
    *,
    environment,
    algorithm,
    curriculum,
    learning_rate: float = 3e-4,
    max_grad_norm: float = 0.5,
    reward_scale: float = 0.1,
    features: int = 256,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    floor = walkable(env)
    env = TransformReward(env, lambda reward: reward_scale * reward)
    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Egocentric(floor=floor, features=features)
        ),
        head=ActorCritic(actor=Categorical(nn.Dense(num_actions)), critic=nn.Dense(1)),
    )

    agent = PPO(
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
    "ppo",
    "jumanji/pac_man",
    hyperparameters={
        "": {
            "num_steps": 30_000_000,
            "podracer": {
                "config": {
                    "rollout_length": 64,
                },
            },
            "environment": {
                "num_envs": 1024,
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 2,
                "entropy_coefficient": 0.01,
                "normalize_advantage": True,
                "gamma": 0.99,
                "gae_lambda": 0.95,
            },
        },
    },
    curricula={
        "usr": {"jumanji/pac_man": ARCHIVE_AUTO_RESET},
        "psr": {"jumanji/pac_man": ARCHIVE_AUTO_RESET},
    },
)
