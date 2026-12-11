import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.algorithms.recurrent_bc import RecurrentBC
from boonta.environments.terminal import Terminal
from boonta.environments.wrappers import LogInfo, MCPStream, RecordEpisodeStatistics, Vectorize
from boonta.utils import resolve_checkpoint
from hangar.scripts.terminal import load_task

from .recurrent_bc_agent_trove import make_network
from . import schedules


def make_environment(options, tokenizer, vocab_size, context_length):
    max_tokens = int(options.max_tokens or context_length - 1)
    if not 1 <= max_tokens < context_length:
        raise ValueError("Evaluation token budget must be below the checkpoint context length")
    env = Terminal(load_task(options.task), **OmegaConf.to_container(options.execution))
    pad = tokenizer.token_to_id("<|endoftext|>")
    end = tokenizer.token_to_id("<|im_end|>")
    if pad is None or end is None:
        raise ValueError("Checkpoint tokenizer lacks required conversation tokens")
    observation_tokens = context_length - 1
    user_prefix = Path(options.user_prefix_file).read_text() if options.get("user_prefix_file") else ""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def packed(text):
        tokens = encode(text)
        if len(tokens) > observation_tokens:
            raise ValueError("Formatted terminal observation exceeds the token buffer")
        return np.pad(np.asarray(tokens, np.int32), (0, observation_tokens - len(tokens)), constant_values=pad)

    def to_action(arguments, cursor):
        def parse(arguments, cursor):
            ids = np.asarray(arguments)[:int(cursor)].tolist()
            try:
                if any(token < 0 or token >= tokenizer.get_vocab_size() for token in ids):
                    raise ValueError("Generated token is outside the tokenizer vocabulary")
                text = tokenizer.decode(ids, skip_special_tokens=False)
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                try:
                    payload = json.loads(text)
                except ValueError:
                    candidates = []
                    decoder = json.JSONDecoder()
                    for match in re.finditer(r"\{", text):
                        try:
                            candidate, _ = decoder.raw_decode(text, match.start())
                        except ValueError:
                            continue
                        if isinstance(candidate, dict) and isinstance(candidate.get("commands"), list):
                            candidates.append(candidate)
                    if not candidates:
                        raise ValueError("No complete JSON command object")
                    payload = candidates[-1]
                return env.encode_action(payload)
            except (ValueError, TypeError):
                return env.encode_action("invalid generated action")
        return jax.pure_callback(
            parse, jax.ShapeDtypeStruct((env.action_bytes,), jnp.int32),
            arguments, cursor, vmap_method="sequential",
        )

    def to_tokens(obs, initial=False):
        def convert(obs):
            text = env.decode_text(obs)
            if initial and user_prefix:
                text = user_prefix + text.replace("Current terminal output:\n", "Current terminal state:\nCurrent Terminal Screen:\n", 1)
            elif not initial:
                text = text.replace("Current terminal output:\n", "New Terminal Output:\n", 1)
            prefix = "" if initial else "<|im_end|>\n"
            if initial and options.system_prompt:
                prefix += f"<|im_start|>system\n{options.system_prompt}<|im_end|>\n"
            return packed(prefix + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
        return jax.pure_callback(
            convert, jax.ShapeDtypeStruct((observation_tokens,), jnp.int32),
            obs, vmap_method="sequential",
        )

    def record_turn(arguments, cursor, truncated):
        ids = np.asarray(arguments)[:int(cursor)].tolist()
        text = tokenizer.decode([token for token in ids if 0 <= token < tokenizer.get_vocab_size()], skip_special_tokens=False)
        path = Path(options.response_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps({"response": text, "tokens": len(ids), "truncated": bool(truncated)}) + "\n")

    return MCPStream(
        env, to_action=to_action, to_tokens=to_tokens,
        initial_to_tokens=lambda obs: to_tokens(obs, initial=True),
        end=end, pad=pad, vocab_size=vocab_size,
        capacity=int(options.max_response_tokens), observation_shape=(observation_tokens,),
        max_tokens=max_tokens,
        on_turn=record_turn if options.get("response_log") else None,
    )


def make(cfg):
    from tokenizers import Tokenizer

    if int(cfg.environment.num_envs) != 1:
        raise ValueError("Initial terminal evaluation supports one environment per recipe")
    run = Path(cfg.checkpoint).resolve()
    source = OmegaConf.load(run / ".hydra/config.yaml")
    tokenizer_path = Path(cfg.terminal.get("tokenizer_path") or source.dataset.kwargs.tokenizer_id)
    if not tokenizer_path.is_absolute() and not tokenizer_path.exists():
        for parent in run.parents:
            if (parent / tokenizer_path).is_file():
                tokenizer_path = parent / tokenizer_path
                break
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    policy = RecurrentBC(
        cfg=instantiate(source.algorithm), network=make_network(source),
        optimizer=optax.chain(
            optax.clip_by_global_norm(source.optimizer.max_grad_norm),
            optax.adamw(
                schedules.learning_rate(source, source.algorithm.batch_size * source.dataset.kwargs.length),
                weight_decay=source.optimizer.weight_decay,
            ),
        ),
    )
    env = make_environment(cfg.terminal, tokenizer, int(source.network.vocab_size), int(source.cell.context_length))
    env = Vectorize(env, num_envs=1)
    env = RecordEpisodeStatistics(env, gamma=1.0)
    env = LogInfo(env, keys=("fired", "generated", "invalid_action", "token_limit", "deadline_expired"),
                  tags=("evaluation",))
    cfg.checkpoint = str(Path(resolve_checkpoint(run)) / "algorithm_state")
    return {"algorithm": policy, "environment": env}
