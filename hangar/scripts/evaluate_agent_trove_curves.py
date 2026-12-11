import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from flax import serialization
from omegaconf import OmegaConf

from hangar.scripts.evaluate_agent_trove import FIELDS, evaluate, make_validation, summarize


def select_validation(dataset, config, count):
    rows = dataset.rows
    assignments = rows.assignments
    if assignments is None:
        raise ValueError("Curve evaluation requires the grouped split")
    names = pd.read_parquet(Path(config.dataset.kwargs.cache_dir) / "raw_metadata.parquet",
                            columns=["trial_name"])["trial_name"].astype("string")
    names = names.str.replace(r"__[A-Za-z0-9]{6,}$", "", regex=True)
    training_names = set(names[(assignments == 0) & names.notna()])
    eligible = np.flatnonzero(rows.index["length"] <= dataset.length)
    indices = rows.index["index"][eligible].astype(np.int64)
    clean = ~(names.iloc[indices].isin(training_names) & names.iloc[indices].notna()).to_numpy()
    clean_positions = eligible[clean]
    selected = np.random.default_rng(42).permutation(clean_positions)[:count]
    if not len(selected):
        raise ValueError("No decontaminated validation trajectories")
    rows.orders[(dataset.length, dataset.seed)] = selected
    record_indices = rows.index["index"][selected].astype(np.int64)
    return {
        "record_indices": record_indices.tolist(), "trajectories": len(selected),
        "eligible_clean_trajectories": len(clean_positions), "selection_seed": 42,
        "record_indices_sha256": hashlib.sha256(record_indices.astype("<i8").tobytes()).hexdigest(),
        "filter": "Exclude normalized trial names present in the training split, matching existing paper plots",
        "task_disjoint_certified": rows.split_manifest["task_disjoint_certified"],
    }


def uncertainty(totals, seed=42):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(1000):
        chosen = rng.integers(0, len(totals), len(totals))
        rows = totals[chosen]
        values.append(rows[:, 0].sum() / rows[:, 2].sum())
    return np.percentile(values, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*")
    parser.add_argument("--final-full", action="store_true")
    arguments = parser.parse_args()
    if arguments.limit < 1:
        parser.error("--limit must be positive")
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.load(arguments.run / ".hydra/config.yaml")
    dataset, _ = make_validation(config)
    selection = select_validation(dataset, config, arguments.limit)
    selection_path = output / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Existing evaluation used a different validation selection")
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    api = wandb.Api()
    run = api.run("noahfarr/behavioral-language-modeling/" + arguments.wandb_run_id)
    snapshots = {}
    for artifact in run.logged_artifacts():
        if artifact.type != "model" or artifact.state != "COMMITTED":
            continue
        step = int(artifact.metadata["step"])
        if arguments.checkpoint_steps is None or step in arguments.checkpoint_steps:
            snapshots[step] = artifact
    if not snapshots:
        raise ValueError("No committed checkpoints selected")
    manifest = {"run": str(arguments.run), "wandb_run_id": arguments.wandb_run_id,
                "steps": sorted(snapshots), "selection": selection}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for step, artifact in sorted(snapshots.items()):
        result_path = output / f"step-{step}.json"
        needs_full = arguments.final_full and step == int(config.num_steps) and not (output / "final-full.json").exists()
        if result_path.exists() and not needs_full:
            print("Already evaluated", step, flush=True)
            continue
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="checkpoint-", dir=output) as directory:
            artifact.download(root=directory, skip_cache=True)
            data = serialization.msgpack_restore((Path(directory) / "model.msgpack").read_bytes())
            if int(np.asarray(data["algorithm_state"]["step"])) != step:
                raise ValueError("Checkpoint step does not match artifact metadata")
            params = data["algorithm_state"]["params"]
            del data
            gc.collect()
            indices, totals = evaluate(str(step), config, params, dataset, selection["trajectories"], "none")
            if indices.tolist() != selection["record_indices"]:
                raise ValueError("Scored trajectories differ from the fixed selection")
            if not np.isfinite(totals).all():
                raise ValueError("Non-finite held-out statistics")
            np.savez(output / f"step-{step}.npz", record_index=indices,
                     fields=np.asarray(FIELDS), totals=totals)
            result = {"step": step, "artifact": artifact.name,
                      "record_indices_sha256": selection["record_indices_sha256"],
                      "trajectories": len(indices), **summarize(totals),
                      "assistant_nll_ci95": uncertainty(totals),
                      "elapsed_seconds": time.monotonic() - start}
            temporary = result_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(result_path)
            print(json.dumps(result), flush=True)
            if needs_full:
                full_selection = select_validation(dataset, config, selection["eligible_clean_trajectories"])
                (output / "final-selection.json").write_text(json.dumps(full_selection, indent=2) + "\n")
                full_indices, full_totals = evaluate("final-full", config, params, dataset, full_selection["trajectories"], "none")
                if not np.isfinite(full_totals).all():
                    raise ValueError("Non-finite full validation statistics")
                np.savez(output / "final-full.npz", record_index=full_indices, fields=np.asarray(FIELDS), totals=full_totals)
                full_result = {"step": step, "trajectories": len(full_indices), **summarize(full_totals),
                               "assistant_nll_ci95": uncertainty(full_totals)}
                (output / "final-full.json").write_text(json.dumps(full_result, indent=2) + "\n")
                print("Full validation", json.dumps(full_result), flush=True)
            del params, totals
            gc.collect()


if __name__ == "__main__":
    main()
