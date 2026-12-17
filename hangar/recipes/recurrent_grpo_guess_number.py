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

CAPACITY = 32
BUDGET = 4096
KL_COEFFICIENT = 0.04
REPLIES = (
    "The secret number is higher.",
    "The secret number is lower.",
    "Correct.",
    "Guess a whole number from {low} to {high}.",
    "Make your first guess.",
)
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are playing a guessing game. Find the secret whole number from {low} to {high} "
    "in at most {guesses} guesses by calling the guess tool.\n"
    "<tools>\n"
    '{{"type": "function", "function": {{"name": "guess", "description": "Guess the secret number.", '
    '"parameters": {{"type": "object", "properties": {{"number": {{"type": "integer"}}}}, "required": ["number"]}}}}}}\n'
    "</tools>\n"
    "Respond with a tool call in this format:\n"
    '<tool_call>\n{{"name": "guess", "arguments": {{"number": {example}}}}}\n</tool_call>\n'
    "The tool replies whether the secret number is higher or lower than your guess."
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
    learning_rate: float = 5e-5,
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
    opening, closing = (
        jnp.asarray(tokenizer.encode(text).ids, jnp.int32) for text in RESPONSE
    )
    bounds = {"low": env.low, "high": env.high}
    replies = [tokenizer.encode(text.format(**bounds)).ids for text in REPLIES]
    reply_length = max(len(reply) for reply in replies)
    replies = jnp.asarray(
        [reply + [pad] * (reply_length - len(reply)) for reply in replies], jnp.int32
    )
    observation_length = len(opening) + reply_length + len(closing)

    def to_action(arguments, cursor):
        def parse(arguments, cursor):
            text = tokenizer.decode(np.asarray(arguments)[: int(cursor)].tolist())
            try:
                number = int(json.loads(text)["arguments"]["number"])
            except Exception:
                number = 0
            return np.int32(number)

        return jax.pure_callback(
            parse,
            jax.ShapeDtypeStruct((), jnp.int32),
            arguments,
            cursor,
            vmap_method="sequential",
        )

    def to_tokens(obs):
        return jnp.concatenate([opening, replies[obs], closing])

    prompt = tokenizer.encode(
        SYSTEM_PROMPT.format(
            **bounds, guesses=num_guesses, example=(env.low + env.high) // 2
        )
    ).ids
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
    "dune_sea/guess_number",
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
        "dune_sea/guess_number": {
            "num_steps": 2_000_000,
            "environment": {
                "num_envs": 32,
            },
            "podracer": {
                "rollout_length": 160,
            },
            "mesh": {
                "num_devices": 1,
            },
            "dtype": "bfloat16",
            "param_dtype": "bfloat16",
        },
    },
)
