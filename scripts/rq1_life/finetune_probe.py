"""Plasticity fine-tuning probe for RQ1: load pretrained network weights only, reset optimizer, adapt on unseen B/S rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

from boonta.utils import load_checkpoint, resolve_checkpoint
from hangar import recipes


def make_podracer(
    *,
    probe: str | None,
    static: bool,
    solo: bool,
    num_envs: int,
    num_steps: int,
    lr: float,
    num_minibatches: int,
    trial_attempts: int = 1,
):
    GlobalHydra.instance().clear()
    overrides = [
        "algorithm=recurrent_ippo",
        "environment=oex/life",
        "environment/auto_reset=optimistic",
        f"environment.num_envs={num_envs}",
        f"environment.auto_reset.num_envs={num_envs}",
        "environment.auto_reset.ratio=64",
        f"num_steps={num_steps}",
        f"optimizer.lr={lr}",
        f"algorithm.num_minibatches={num_minibatches}",
        f"+environment.kwargs.static={'true' if static else 'false'}",
        f"+environment.kwargs.solo={'true' if solo else 'false'}",
        f"+environment.trial_attempts={trial_attempts}",
        "logger=[file]",
    ]
    if probe is not None:
        overrides.append(f"+environment.kwargs.probe={probe}")

    with initialize_config_dir(config_dir="/home/farr/boonta/hangar/config", version_base=None):
        cfg = compose(config_name="train", return_hydra_config=True, overrides=overrides)
        HydraConfig.instance().set_config(cfg)
    return recipes.make(cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir/step or 'scratch'")
    parser.add_argument("--source-solo", action="store_true", help="Whether source checkpoint was trained with solo=True")
    parser.add_argument("--source-static", action="store_true", help="Whether source checkpoint was trained with static=True")
    parser.add_argument("--source-trial-attempts", type=int, default=1, help="trial_attempts used when training source checkpoint")
    parser.add_argument("--probe", type=str, required=True, help="Target unseen probe rule (e.g. seeds, day_and_night)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=50_000_000)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "finetune_curve.json"

    t0 = time.perf_counter()

    # 1. Optionally extract ONLY network params from the pretrained checkpoint
    pretrained_params = None
    if args.checkpoint != "scratch":
        src_podracer = make_podracer(
            probe=None,
            static=args.source_static,
            solo=args.source_solo,
            num_envs=64,
            num_steps=1_000_000,
            lr=args.lr,
            num_minibatches=4,
            trial_attempts=args.source_trial_attempts,
        )
        ckpt_path = resolve_checkpoint(args.checkpoint)
        restored = load_checkpoint(ckpt_path, src_podracer.init(jax.random.key(0)))
        pretrained_params = restored.algorithm_state.params
        del src_podracer, restored

    # 2. Build fresh Solo target probe environment + fresh Adam optimizer state (step=0)
    podracer = make_podracer(
        probe=args.probe,
        static=False,
        solo=True,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        lr=args.lr,
        num_minibatches=args.num_minibatches,
    )

    key = jax.random.key(10_000 + args.seed)
    init_key, train_key = jax.random.split(key)
    state = podracer.init(init_key)

    if pretrained_params is not None:
        # Inject ONLY pretrained network parameters; keep fresh optimizer state and step=0!
        state = state.replace(
            algorithm_state=state.algorithm_state.replace(params=pretrained_params)
        )

    num_updates = max(1, int(args.num_steps) // (podracer.batch_size * args.num_epochs))
    train_keys = jax.random.split(train_key, args.num_epochs)

    history = []
    for epoch in range(args.num_epochs):
        ep_t0 = time.perf_counter()
        state, logs = podracer.train(state, train_keys[epoch], num_updates)
        ep_dt = time.perf_counter() - ep_t0
        total_steps = int((epoch + 1) * num_updates * podracer.batch_size)
        row = {
            "epoch": epoch + 1,
            "steps": total_steps,
            "wall_seconds": round(ep_dt, 2),
        }
        for name, value in logs.items():
            clean = name.replace("episode_statistics/", "training/")
            val = float(np.nanmean(np.asarray(value)))
            if np.isfinite(val):
                row[clean] = val
        history.append(row)
        print(
            f"[FT {args.probe} seed={args.seed}] ep {epoch + 1:2d}/{args.num_epochs} "
            f"steps={total_steps/1e6:5.1f}M | ret={row.get('training/episode_return', float('nan')):6.3f} "
            f"| cells={row.get('info/total_cells', float('nan')):5.1f} "
            f"| ent={row.get('actor/entropy', float('nan')):5.2f} ({ep_dt:.1f}s)",
            flush=True,
        )

    podracer.close(state)
    payload = {
        "checkpoint": args.checkpoint,
        "probe": args.probe,
        "seed": args.seed,
        "num_steps": int(args.num_epochs * num_updates * podracer.batch_size),
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"[SAVED] {out_file}", flush=True)


if __name__ == "__main__":
    main()
