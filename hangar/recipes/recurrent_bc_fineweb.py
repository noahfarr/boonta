import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import Timestep, datasets
from boonta.networks import ChunkedCategorical, Embed, Network
from boonta.utils import log_schedule

from . import recipe

END_OF_TEXT_ID = 50256
EMBEDDING_STD = 0.02


class TiedTokenEmbedding(nn.Module):
    embed: nn.Embed

    @nn.compact
    def __call__(self, obs, action=None):
        return self.embed(obs)


class TokenInitialization:
    num_agents = 1

    def __init__(self, num_envs, pad_id):
        self.num_envs, self.pad_id = num_envs, pad_id

    def init(self, key):
        return None, Timestep(
            obs=jnp.full((self.num_envs,), self.pad_id, jnp.int32),
            reward=jnp.zeros(self.num_envs, jnp.float32),
            terminated=jnp.ones(self.num_envs, bool),
            truncated=jnp.zeros(self.num_envs, bool),
        )

    def step(self, key, state, action):
        raise NotImplementedError("Pretraining data is offline.")

    def close(self, state):
        pass


def make_network(vocab_size, features, torso, dtype, param_dtype):
    embed = Embed(
        vocab_size,
        features,
        embedding_init=nn.initializers.normal(EMBEDDING_STD),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    return Network(
        feature_extractor=TiedTokenEmbedding(embed=embed),
        torso=torso,
        head=ChunkedCategorical(embed),
    )


def decayed_parameters(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: path[-1].key in ("kernel", "embedding"), params
    )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dataset,
    cell,
    stack,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 6e-4,
    max_grad_norm: float = 1.0,
    weight_decay: float = 0.1,
    vocab_size: int = 50_257,
):
    offline_dataset = datasets.make(**dataset)
    batch_positions = algorithm.batch_size * offline_dataset.length
    schedule = log_schedule(
        optax.warmup_cosine_decay_schedule(
            0.0,
            learning_rate,
            warmup_steps=2000,
            decay_steps=num_steps // batch_positions,
            end_value=6e-5,
        ),
        "optimizer/learning_rate",
    )
    network = make_network(
        vocab_size, cell.features, instantiate(stack), dtype, param_dtype
    )
    agent = instantiate(algorithm)(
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
    env = TokenInitialization(environment.num_envs, END_OF_TEXT_ID)
    agent, env, pit = instantiate(curriculum)(agent, env)
    return {
        "algorithm": agent,
        "environment": env,
        "dataset": offline_dataset,
        "pit": pit,
    }


recipe(
    make,
    "recurrent_bc",
    "fineweb",
    podracer="quadinaros",
    groups={
        "cell": "gpt2",
        "stack": "default",
        "dataset": "fineweb",
    },
    search_space={
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-4,
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "recipe.weight_decay": {
            "distribution": "log_normal",
            "min": 0.001,
            "max": 0.3,
            "center": "${recipe.weight_decay}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
    },
    hyperparameters={
        "fineweb": {
            "num_steps": 122_880_000,
            "metric": "network/nll",
            "algorithm": {
                "batch_size": 6,
            },
            "podracer": {
                "batch_shape": ["${algorithm.batch_size}", "${dataset.kwargs.length}"],
            },
            "mesh": {
                "num_devices": 1,
            },
            "dtype": "bfloat16",
        },
    },
)
