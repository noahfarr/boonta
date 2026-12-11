import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf
from rich.text import Text
from tokenizers import Tokenizer

from boonta.utils.checkpoint import load_checkpoint, resolve_checkpoint
from hangar import resolvers  # noqa: F401
from hangar.recipes.recurrent_bc_agent_trove import make_network
from hangar.scripts.chat_tui import DIM, MUTED, TEXT, ChatApp

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
WARNING = "#e5a50a"
SUCCESS = "#57c78a"
REPLY_FIELD = re.compile(
    r'"(analysis|plan|keystrokes|task_complete)"\s*:\s*(?:"((?:[^"\\]|\\.)*)|(true|false))',
    re.DOTALL,
)


def unescape(value):
    try:
        return json.loads(f'"{value}"', strict=False)
    except ValueError:
        return value


def parse_reply(text):
    reply = {"analysis": "", "plan": "", "commands": [], "task_complete": False}
    matches = list(REPLY_FIELD.finditer(text))
    for match in matches:
        name, value, flag = match.groups()
        if name == "task_complete":
            reply[name] = flag == "true"
        elif name == "keystrokes" and value is not None:
            reply["commands"].append(unescape(value).rstrip("\n"))
        elif value is not None:
            reply[name] = unescape(value)
    return reply if matches else None


def is_valid_json(text):
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def format_reply(text, accent, finished=False):
    reply = parse_reply(text)
    result = Text()
    if reply is None:
        result.append(text, style=TEXT)
    else:
        if reply["analysis"]:
            result.append("analysis\n", style=DIM)
            result.append(reply["analysis"] + "\n\n", style=TEXT)
        if reply["plan"]:
            result.append("plan\n", style=DIM)
            result.append(reply["plan"] + "\n\n", style=TEXT)
        for command in reply["commands"]:
            result.append("$ ", style=accent)
            result.append((command or "(wait)") + "\n", style=MUTED if not command else TEXT)
        if reply["task_complete"]:
            result.append("\n✓ marked task complete\n", style=SUCCESS)
    if finished and not is_valid_json(text):
        result.append("\n⚠ not valid JSON", style=WARNING)
    return result


class AgentTroveApp(ChatApp):
    _rendered = None

    def render_reply(self):
        self._rendered = (self._reply, self._text)
        self._reply.update(format_reply(self._text, self._accent))

    def pump(self):
        reply = self._reply
        super().pump()
        if reply is None or self._reply is reply or self._rendered is None:
            return
        widget, text = self._rendered
        if widget is reply:
            reply.update(format_reply(text, self._accent, finished=True))


class AgentTroveChat:
    def __init__(self, run, system=None, budget=1024, seed=0, temperature=0.7, top_k=20, top_p=0.9):
        config = OmegaConf.load(Path(run) / ".hydra" / "config.yaml")
        checkpoint = Path(resolve_checkpoint(str(run))) / "algorithm_state"
        self.params = load_checkpoint(checkpoint)["params"]
        self.repo_id = str(OmegaConf.select(config, "loggers.wandb.name") or run)
        self.network = make_network(config)
        self.tokenizer = Tokenizer.from_file(str(config.dataset.kwargs.tokenizer_id))
        self.context_length = int(config.cell.context_length)
        self.system, self.budget, self.seed = system, budget, seed
        self.temperature, self.top_p = temperature, top_p
        self.end_ids = self.encode(IM_END + "\n")
        self.stop_ids = {
            self.tokenizer.token_to_id(IM_END),
            self.tokenizer.token_to_id("<|endoftext|>"),
        }

        def sample(key, logits):
            values, indices = jax.lax.top_k(logits / temperature, top_k)
            probabilities = jax.nn.softmax(values, axis=-1)
            keep = jnp.cumsum(probabilities, axis=-1) - probabilities < top_p
            values = jnp.where(keep, values, -jnp.inf)
            choice = jax.random.categorical(key, values, axis=-1)
            return jnp.take_along_axis(indices, choice[:, None], axis=-1)[:, 0]

        @jax.jit
        def decode(params, carry, token, key, done):
            carry, dist = self.network.apply(
                params, token[:, None], None, None, done, carry=carry, temperature=1.0
            )
            return carry, sample(key, dist.project(dist.features)[:, -1])

        self.decode = decode
        self.reset()

    def reset(self):
        self.carry = self.network.initialize_carry(jax.random.key(self.seed), (1, 1))
        self.key = jax.random.key(self.seed + 1)
        self.fresh = True
        self.open_turn = False
        self.used = 0
        self.tps = 0.0

    def unload(self):
        for array in jax.tree.leaves((self.params, self.carry)):
            array.delete()
        self.decode = None
        jax.clear_caches()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_message(self, role, content):
        return self.encode(f"{IM_START}{role}\n") + self.encode(content + IM_END + "\n")

    def step(self, token_id):
        self.key, key = jax.random.split(self.key)
        done = jnp.array([[self.fresh]], dtype=jnp.bool_)
        token = jnp.array([token_id], dtype=jnp.int32)
        self.carry, sampled = self.decode(self.params, self.carry, token, key, done)
        self.fresh = False
        self.used += 1
        return int(sampled[0])

    def feed(self, token_ids):
        sampled = None
        for token_id in token_ids:
            sampled = self.step(token_id)
        return sampled

    def stream(self, message):
        prompt = self.end_ids if self.open_turn else []
        if self.fresh and self.system:
            prompt = prompt + self.encode_message("system", self.system)
        prompt = prompt + self.encode_message("user", message) + self.encode(f"{IM_START}assistant\n")
        if self.used + len(prompt) + self.budget > self.context_length:
            raise ValueError(f"conversation would pass the {self.context_length} context limit")

        token_id = self.feed(prompt)
        self.open_turn = True
        generated, printed = [], 0
        start = time.monotonic()
        for _ in range(self.budget):
            if token_id in self.stop_ids:
                self.feed(self.end_ids)
                self.open_turn = False
                break
            generated.append(token_id)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            if not text.endswith("�"):
                yield text[printed:]
                printed = len(text)
            token_id = self.step(token_id)
        elapsed = time.monotonic() - start
        self.tps = len(generated) / elapsed if elapsed > 0 else 0.0


def send_file(app, argument):
    try:
        app.send(Path(argument).read_text())
    except OSError as error:
        return f"could not read {argument}: {error.strerror}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--system")
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--accent", default="#5b8def")
    arguments = parser.parse_args()

    def build_engine(model):
        return AgentTroveChat(
            model,
            system=arguments.system,
            budget=arguments.budget,
            seed=arguments.seed,
            temperature=arguments.temperature,
            top_k=arguments.top_k,
            top_p=arguments.top_p,
        )

    AgentTroveApp(
        build_engine,
        title="agent trove",
        assistant="agent",
        model=arguments.run[0],
        accent=arguments.accent,
        models=arguments.run,
        commands={"/file": ("send a file as a message", send_file)},
    ).run()


if __name__ == "__main__":
    main()
