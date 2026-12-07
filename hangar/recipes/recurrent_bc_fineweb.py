import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import datasets
from boonta.algorithms.recurrent_bc import RecurrentBC
from boonta.networks import Categorical, Network, Unembed
from boonta.utils import Timestep

from . import recipe


END_OF_TEXT_ID = 50256
EMBEDDING_STD = 0.02


class TiedTokenEmbedding(nn.Module):
    embed: nn.Embed

    @nn.compact
    def __call__(self, obs, action=None, reward=None, done=None):
        return self.embed(obs)



class TokenInitialization:
    num_agents = 1

    def __init__(self, num_envs, pad_id):
        self.num_envs, self.pad_id = num_envs, pad_id

    def init(self, key):
        return None, Timestep(
            obs=jnp.full((self.num_envs,), self.pad_id, jnp.int32),
            action=jnp.zeros(self.num_envs, jnp.int32),
            reward=jnp.zeros(self.num_envs, jnp.float32),
            terminated=jnp.ones(self.num_envs, bool),
            truncated=jnp.zeros(self.num_envs, bool),
        )

    def step(self, key, state, action):
        raise NotImplementedError("pretraining data is offline")

    def close(self, state):
        pass

def make_network(vocab_size, features, torso, dtype):
    embed = nn.Embed(
        vocab_size,
        features,
        embedding_init=nn.initializers.normal(EMBEDDING_STD),
        dtype=dtype,
    )
    return Network(
        feature_extractor=TiedTokenEmbedding(embed=embed),
        torso=torso,
        head=Categorical(Unembed(embed=embed)),
    )


def decayed_parameters(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: path[-1].key in ("kernel", "embedding"), params
    )


def make(cfg, *, learning_rate: float = 6e-4, max_grad_norm: float = 1.0, weight_decay: float = 0.1):
    dataset = datasets.make(**cfg.dataset)
    batch_positions = cfg.algorithm.batch_size * dataset.length
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, learning_rate, warmup_steps=2000, decay_steps=cfg.num_steps // batch_positions, end_value=6e-5
    )
    network = make_network(
        cfg.network.vocab_size, cfg.cell.features, instantiate(cfg.stack), cfg.network.dtype
    )
    algorithm = RecurrentBC(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(
                schedule,
                b1=0.9,
                b2=0.99,
                weight_decay=weight_decay,
                mask=decayed_parameters,
            ),
        ),
    )
    environment = TokenInitialization(cfg.environment.num_envs, END_OF_TEXT_ID)
    algorithm, environment, pit, lap = instantiate(cfg.curriculum)(algorithm, environment)
    return {
        "algorithm": algorithm,
        "environment": environment,
        "dataset": dataset,
        "pit": pit,
        "lap": lap,
    }


recipe(
    make,
    "recurrent_bc",
    "fineweb",
    podracer="quadinaros",
    groups={
        "dataset": "fineweb",
    },
    hyperparameters={
        "fineweb": {
            "num_steps": 122_880_000,
            "num_epochs": 100,
            "score": "network/nll",
            "network": {
                "vocab_size": 50_257,
                "dtype": "bfloat16",
            },
            "algorithm": {
                "batch_size": 6,
            },
            "podracer": {
                "config": {
                    "batch_shape": ["${algorithm.batch_size}", "${dataset.kwargs.length}"],
                    "mesh": {
                        "count": 1,
                    },
                },
            },
        },
    },
)
