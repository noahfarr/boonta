import argparse
import json
import time
from pathlib import Path
from uuid import uuid4

import wandb
from flax import serialization
from omegaconf import OmegaConf

from boonta.utils.checkpoint import load_checkpoint


def upload(run_directory, run, config, state, state_path):
    latest = run_directory / "checkpoints" / "latest"
    interval = max(1, int(config["num_steps"]) // 16)
    completed = False
    checkpoints = [path for path in latest.glob("[0-9]*") if path.name.isdigit()]
    for checkpoint in sorted(checkpoints, key=lambda path: int(path.name)):
        step = int(checkpoint.name)
        if not (checkpoint / "_CHECKPOINT_METADATA").is_file():
            continue
        previous = state.get("step")
        if previous is not None and (
            step <= previous
            or step // interval <= previous // interval and step < int(config["num_steps"])
        ):
            continue
        items = sorted(path for path in checkpoint.iterdir() if (path / "_METADATA").is_file())
        if not any(path.name == "algorithm_state" for path in items):
            continue
        data = {item.name: load_checkpoint(item) for item in items}
        model = wandb.Artifact(f"model-{run.id}", type="model", metadata={"step": step})
        with model.new_file("model.msgpack", mode="wb") as file:
            file.write(serialization.to_bytes(data))
        with model.new_file("config.json", mode="w") as file:
            json.dump(config, file)
        run.log_artifact(model, aliases=["latest", f"step-{step}"]).wait()
        state["step"] = step
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(state_path)
        print(f"Uploaded {run_directory.name} step {step} to {run.url}", flush=True)
        completed = step >= int(config["num_steps"])
    return completed or state.get("step", -1) >= int(config["num_steps"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="behavioral-language-modeling")
    parser.add_argument("--interval-seconds", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    arguments = parser.parse_args()
    if arguments.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")
    active = []
    try:
        for directory in arguments.run:
            config = OmegaConf.to_container(OmegaConf.load(directory / ".hydra" / "config.yaml"))
            state_path = directory / ".wandb-checkpoints.json"
            destination = f"{arguments.entity}/{arguments.project}"
            state = json.loads(state_path.read_text()) if state_path.exists() else {
                "id": uuid4().hex[:8], "destination": destination,
            }
            if state["destination"] != destination:
                raise ValueError(f"{directory} already uploads to {state['destination']}")
            state_path.write_text(json.dumps(state))
            run = wandb.init(
                entity=arguments.entity,
                project=arguments.project,
                id=state["id"],
                resume="allow",
                name=directory.name,
                group="agent_trove",
                job_type="checkpoint-archive",
                config=config,
                dir=str(directory),
                mode="online",
                reinit="create_new",
            )
            active.append((directory, run, config, state, state_path))
        while active:
            for entry in active[:]:
                try:
                    completed = upload(*entry)
                except Exception as error:
                    print(f"Upload failed for {entry[0]}: {error}", flush=True)
                    if arguments.once:
                        raise
                    continue
                if completed:
                    entry[1].finish()
                    active.remove(entry)
            if arguments.once:
                break
            if active:
                time.sleep(arguments.interval_seconds)
    finally:
        for _, run, *_ in active:
            run.finish()


if __name__ == "__main__":
    main()
