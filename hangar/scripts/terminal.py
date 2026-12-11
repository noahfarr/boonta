import argparse
import json
from pathlib import Path

import jax
import numpy as np

from boonta.environments.terminal import Terminal, TerminalTask


def load_task(path):
    data = json.loads(Path(path).read_text())
    expected = data["expected_files"]
    if not isinstance(expected, dict) or not expected:
        raise ValueError("A development task needs nonempty expected_files")
    if not all(isinstance(name, str) and isinstance(text, str) for name, text in expected.items()):
        raise ValueError("Expected files must map relative paths to text")

    def verify(workspace):
        try:
            return all(workspace.read_file(name) == text.encode("utf-8")
                       for name, text in expected.items())
        except (OSError, ValueError):
            return False

    return TerminalTask(data["name"], data["instruction"], data.get("files", {}), verify)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--image", default="boonta-terminal:latest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=32)
    args = parser.parse_args()
    env = Terminal(load_task(args.task), image=args.image, max_steps=args.max_steps)
    key = jax.random.key(args.seed)
    state = None
    try:
        key, reset_key = jax.random.split(key)
        state, timestep = env.init(reset_key)
        print(env.decode_text(timestep.obs), flush=True)
        while True:
            try:
                text = input("Action JSON> ")
            except EOFError:
                break
            key, step_key = jax.random.split(key)
            state, timestep = env.step(step_key, state, env.encode_action(text))
            print(env.decode_text(timestep.obs), flush=True)
            print(json.dumps({
                "reward": float(timestep.reward), "terminated": bool(timestep.terminated),
                "truncated": bool(timestep.truncated),
                **{name: np.asarray(value).item() for name, value in timestep.info.items()
                   if name != "final_observation"},
            }), flush=True)
            if bool(timestep.done):
                break
    finally:
        if state is not None:
            env.close(state)
            jax.effects_barrier()
        env.shutdown()


if __name__ == "__main__":
    main()
