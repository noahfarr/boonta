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

from . import recipe

# The planes the Jumanji adapter builds for PacMan, in order.
FLOOR, PLAYER, GHOSTS, POWER_UPS, PELLETS, SCARED = range(6)


def centred(planes, radius: int):
    """The board shifted so PacMan sits in the middle, cropped to 2 * radius + 1 cells a side.

    Jumanji's PacMan wraps at the edges of the board, so shifting with wrap-around matches the game.
    """
    rows, columns, _ = planes.shape
    where = jnp.argmax(planes[..., PLAYER].reshape(-1))
    row, column = where // columns, where % columns
    shifted = jnp.roll(planes, (rows // 2 - row, columns // 2 - column), axis=(0, 1))
    return shifted[
        rows // 2 - radius : rows // 2 + radius + 1,
        columns // 2 - radius : columns // 2 + radius + 1,
    ]


class Egocentric(nn.Module):
    """Every piece on every walkable cell, plus a local view centred on PacMan.

    The maze is the same in every episode, so the global part reads PacMan, the ghosts, the
    power-ups and the pellets on the walkable cells alone (`floor`). The local view shows the
    floor, ghosts, power-ups and pellets within `radius` cells of PacMan. The frightened time left
    joins both.
    """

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
    """The cells PacMan can stand on, as indices into the flattened board. The maze never changes."""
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
    # Jumanji pays 10 per pellet and 50 per power-up; scaled by 0.1, a pellet is worth one.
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
    # The settings of the psr branch's PacMan runs (hyperparameters/ppo/jumanji/pac_man.yaml there).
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
        "usr": {"jumanji/pac_man": {}},
        "psr": {"jumanji/pac_man": {}},
    },
)
