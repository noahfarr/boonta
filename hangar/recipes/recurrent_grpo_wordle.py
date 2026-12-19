import dataclasses
import json

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.auxiliary_losses import Anchor, k3
from boonta.environments.wrappers import MCP, Group, RecordEpisodeStatistics
from boonta.networks import (
    Chunk,
    Chunked,
    ChunkedCategorical,
    Embed,
    LoRA,
    Network,
    Qwen3,
    materialize_gradients,
    quantize,
)
from boonta.networks.pretrained import init_fn
from boonta.utils import load_config, load_qwen3, load_tokenizer, load_weights

from . import recipe

WORD_LENGTH = 5
CAPACITY = 32
BUDGET = 4096
KL_COEFFICIENT = 0.04
FEEDBACK = ["0", "1", "2", "3"]
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are playing Wordle. Guess the secret five-letter word by calling the wordle tool.\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "wordle", "description": "Submit a five-letter guess.", '
    '"parameters": {"type": "object", "properties": {"guess": {"type": "string"}}, "required": ["guess"]}}}\n'
    "</tools>\n"
    "Respond with a tool call in this format:\n"
    '<tool_call>\n{"name": "wordle", "arguments": {"guess": "crane"}}\n</tool_call>\n'
    "The tool replies with one digit per letter: 2 if the letter is in the right place, "
    "1 if it is in the word elsewhere, 0 if it is not in the word, and 3 if it is unknown, "
    "as on the empty board the game starts with or after a guess that is not a word."
)
RESPONSE = (
    "<|im_end|>\n<|im_start|>user\n<tool_response>\n",
    "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
)


class TokenFeatureExtractor(nn.Module):
    embed: nn.Embed

    @nn.compact
    def __call__(self, obs, action=None):
        return Chunk(self.embed(obs["tokens"]), obs["valid"])


def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    dtype,
    param_dtype,
    learning_rate: float = 1e-05,
    max_grad_norm: float = 0.5,
    repo_id: str = "Qwen/Qwen3-0.6B",
):
    env = environments.make(**environment)
    num_guesses = env.time_limit()

    config = load_config(repo_id)
    vocab_size = config["vocab_size"]
    tokenizer = load_tokenizer(repo_id)

    start = tokenizer.token_to_id("<tool_call>")
    end = tokenizer.token_to_id("</tool_call>")
    pad = tokenizer.token_to_id("<|endoftext|>")
    feedback = jnp.asarray(
        [tokenizer.token_to_id(token) for token in FEEDBACK], jnp.int32
    )
    opening, closing = (
        jnp.asarray(tokenizer.encode(text).ids, jnp.int32) for text in RESPONSE
    )
    observation_length = len(opening) + WORD_LENGTH + len(closing)

    def to_action(arguments, cursor):
        def parse(arguments, cursor):
            text = tokenizer.decode(np.asarray(arguments)[: int(cursor)].tolist())
            try:
                guess = json.loads(text)["arguments"]["guess"].lower()
                letters = [ord(character) - ord("a") for character in guess]
            except Exception:
                letters = []
            letters = [letter for letter in letters if 0 <= letter < 26][:WORD_LENGTH]
            letters = letters + [0] * (WORD_LENGTH - len(letters))
            return np.asarray(letters, np.int32)

        return jax.pure_callback(
            parse,
            jax.ShapeDtypeStruct((WORD_LENGTH,), jnp.int32),
            arguments,
            cursor,
            vmap_method="sequential",
        )

    def to_tokens(obs):
        cells = obs.reshape(WORD_LENGTH, 3)
        revealed = cells.sum(-1) > 0
        digits = jnp.where(revealed, feedback[cells.argmax(-1)], feedback[3])
        return jnp.concatenate([opening, digits.astype(jnp.int32), closing])

    prompt = tokenizer.encode(SYSTEM_PROMPT).ids
    env = MCP(
        env,
        to_action=to_action,
        to_tokens=to_tokens,
        start=start,
        end=end,
        pad=pad,
        vocab_size=vocab_size,
        capacity=CAPACITY,
        observation_shape=(observation_length,),
        action_shape=(),
        prompt=prompt,
    )
    game_length = (
        len(prompt) + env.time_limit() + (num_guesses + 1) * observation_length
    )
    env = instantiate(environment.auto_reset, env)
    env = Group(
        env,
        num_steps=podracer.rollout_length,
        group_size=algorithm.group_size,
    )

    dtype = jnp.dtype(dtype)
    param_dtype = jnp.dtype(param_dtype)
    qwen3 = Qwen3(
        features=config["hidden_size"],
        num_layers=config["num_hidden_layers"],
        num_heads=config["num_attention_heads"],
        num_groups=config["num_key_value_heads"],
        head_dim=config["head_dim"],
        hidden_dim=config["intermediate_size"],
        max_wavelength=config["rope_theta"],
        context_length=game_length + game_length % 2,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    weights = load_weights(repo_id)
    pretrained_params = jax.tree.map(np.asarray, load_qwen3(qwen3, weights)["params"])
    quantized_params = jax.tree.map(np.asarray, quantize(pretrained_params))
    embeddings = np.asarray(
        jnp.asarray(weights["model.embed_tokens.weight"], dtype=param_dtype)
    )
    embed = Embed(
        vocab_size,
        config["hidden_size"],
        dtype=dtype,
        param_dtype=param_dtype,
        embedding_init=nn.with_partitioning(init_fn(embeddings), ("model", "data")),
    )
    torso = Chunked(
        LoRA(
            block=qwen3,
            params=quantized_params,
            rank=8,
            alpha=16.0,
        ),
        budget=BUDGET,
    )
    network = Network(
        feature_extractor=TokenFeatureExtractor(embed=embed),
        torso=torso,
        head=ChunkedCategorical(embed),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            materialize_gradients(),
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    _, timestep = jax.eval_shape(env.init, jax.random.key(0))
    timestep = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), timestep)
    initial = jax.jit(lambda key: agent.init(key, timestep)[0].params["params"])(
        jax.random.key(0)
    )
    agent = dataclasses.replace(
        agent,
        auxiliary_losses=(
            Anchor({"params": initial}, coefficient=KL_COEFFICIENT, divergence=k3),
        ),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "recurrent_grpo",
    "dune_sea/wordle",
    search_space={
        "algorithm.group_size": {
            "distribution": "uniform_pow2",
            "min": 2,
            "max": 16,
            "center": "${algorithm.group_size}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 16,
            "center": "${algorithm.num_minibatches}",
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 4,
            "center": "${algorithm.update_epochs}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-6,
            "max": 1e-4,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 30,
            },
            "environment": {
                "num_envs": 128,
            },
        },
        "dune_sea/wordle": {
            "environment": {
                "num_envs": 32,
                "kwargs": {
                    "green_reward": 0.02,
                    "yellow_reward": 0.01,
                    "invalid_penalty": 0.02,
                },
            },
            "podracer": {
                "rollout_length": 192,
            },
            "mesh": {
                "num_devices": 1,
            },
            "dtype": "bfloat16",
            "param_dtype": "bfloat16",
        },
    },
)
