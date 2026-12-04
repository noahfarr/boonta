"""Overnight RQ1 + RQ2 ablation orchestrator for oex/life (SpatialLifeNetwork).

Phases:
    1. Lifetimes (300M steps x 5 conditions x 3 seeds = 4.5B env-steps):
       - RQ1 2x2 factorial: static_solo, dynamic_solo, static_2p, dynamic_2p
       - RQ2 multi-attempt meta-RL: dynamic_2p_trial (K=3 attempts/trial keeping MinGRU carry alive)
    2. RQ1 Behavioral Plasticity Fine-Tuning: all 5 final checkpoints + 0M scratch baseline x 3 seeds
       fine-tuned with fresh Adam (40M steps) on two unseen B/S rules (`seeds` B2/S and `day_and_night`).
    3. RQ1 Representation Diagnostics (dormant units, effective rank, L2 norm), Zero-Shot Probe Transfer,
       Round-Robin Tournament, AND RQ2 Multi-Attempt In-Context Adaptation Probes (Attempts 1..5 with
       persistent carry vs. reset-carry control across all 5 unseen B/S probes), plus figure & report.

Note: Never imports JAX in the parent process so every child subprocess gets 100% of GPU VRAM cleanly.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

import numpy as np

BOONTA_ROOT = Path("/home/farr/boonta")
OUT_ROOT = BOONTA_ROOT / "outputs" / "rq1_life"
SCRIPTS_DIR = BOONTA_ROOT / "scripts" / "rq1_life"

# (name, static, solo, trial_attempts)
CONDITIONS = (
    ("static_solo",      True,  True,  1),
    ("dynamic_solo",     False, True,  1),
    ("static_2p",        True,  False, 1),
    ("dynamic_2p",       False, False, 1),
    ("dynamic_2p_trial", False, False, 3),
)
FINETUNE_PROBES = ("seeds", "day_and_night")


def log(msg: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "overnight.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], tag: str) -> bool:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/farr/oex" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.perf_counter()
    log(f"START {tag}")
    proc = subprocess.run(cmd, cwd=str(BOONTA_ROOT), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        log(f"FAIL  {tag} (exit={proc.returncode}, {dt/60:.1f}m)")
        return False
    log(f"DONE  {tag} ({dt/60:.1f}m)")
    return True


def lifetime_done(run_dir: Path, expected_epochs: int) -> bool:
    m_path = run_dir / "metrics.npz"
    if not m_path.exists():
        return False
    try:
        d = np.load(m_path)
        return len(d["steps"]) >= expected_epochs + 1
    except Exception:
        return False


def latest_checkpoint_dir(run_dir: Path) -> Path | None:
    latest = run_dir / "checkpoints" / "latest"
    if not latest.exists():
        return None
    steps = sorted(
        (int(p.name), p) for p in latest.iterdir() if p.is_dir() and p.name.isdigit()
    )
    return steps[-1][1] if steps else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifetime-steps", type=int, default=300_000_000)
    parser.add_argument("--lifetime-epochs", type=int, default=10)
    parser.add_argument("--finetune-steps", type=int, default=40_000_000)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0005)
    args = parser.parse_args()
    if not Path("/home/farr/oex/oex/__init__.py").exists():
        raise FileNotFoundError("/home/farr/oex is not accessible in this environment")

    t_all = time.perf_counter()
    log(
        f"=== Starting Overnight RQ1 + RQ2 Life Ablations: "
        f"lifetime={args.lifetime_steps/1e6:.0f}M x {len(CONDITIONS)} conds x {len(args.seeds)} seeds, "
        f"finetune={args.finetune_steps/1e6:.0f}M x {len(FINETUNE_PROBES)} probes ==="
    )

    # Phase 1: Interleaved by seed so every completed seed gives full 5-condition coverage
    for seed in args.seeds:
        for cond_name, is_static, is_solo, trial_attempts in CONDITIONS:
            run_dir = OUT_ROOT / "lifetimes" / cond_name / f"seed_{seed}"
            tag = f"lifetime/{cond_name}/seed_{seed}"
            if lifetime_done(run_dir, args.lifetime_epochs):
                log(f"SKIP  {tag} (already complete)")
                continue
            cmd = [
                "uv", "run", "--no-sync", "boonta", "train",
                "algorithm=recurrent_ippo",
                "environment=oex/life",
                "environment/auto_reset=optimistic",
                "logger=[file,orbax]",
                f"environment.num_envs={args.num_envs}",
                f"environment.auto_reset.num_envs={args.num_envs}",
                "environment.auto_reset.ratio=64",
                f"algorithm.num_minibatches={args.num_minibatches}",
                f"num_steps={args.lifetime_steps}",
                f"num_epochs={args.lifetime_epochs}",
                f"optimizer.lr={args.lr}",
                f"seed={seed}",
                f"+environment.kwargs.static={'true' if is_static else 'false'}",
                f"+environment.kwargs.solo={'true' if is_solo else 'false'}",
                f"+environment.trial_attempts={trial_attempts}",
                f"hydra.run.dir={run_dir}",
            ]
            run_cmd(cmd, tag)

    # Phase 2: RQ1 Behavioral Plasticity Fine-Tuning Probes
    for seed in args.seeds:
        for probe in FINETUNE_PROBES:
            scratch_dir = OUT_ROOT / "finetune" / probe / "scratch" / f"seed_{seed}"
            tag = f"finetune/{probe}/scratch/seed_{seed}"
            if (scratch_dir / "finetune_curve.json").exists():
                log(f"SKIP  {tag}")
            else:
                cmd = [
                    "uv", "run", "--no-sync", "python", str(SCRIPTS_DIR / "finetune_probe.py"),
                    "--checkpoint", "scratch",
                    "--probe", probe,
                    "--seed", str(seed),
                    "--num-steps", str(args.finetune_steps),
                    "--num-epochs", str(args.finetune_epochs),
                    "--num-envs", str(args.num_envs),
                    "--num-minibatches", str(args.num_minibatches),
                    "--lr", str(args.lr),
                    "--out-dir", str(scratch_dir),
                ]
                run_cmd(cmd, tag)

            for cond_name, is_static, is_solo, trial_attempts in CONDITIONS:
                ft_dir = OUT_ROOT / "finetune" / probe / cond_name / f"seed_{seed}"
                tag = f"finetune/{probe}/{cond_name}/seed_{seed}"
                if (ft_dir / "finetune_curve.json").exists():
                    log(f"SKIP  {tag}")
                    continue
                src_dir = OUT_ROOT / "lifetimes" / cond_name / f"seed_{seed}"
                ckpt = latest_checkpoint_dir(src_dir)
                if ckpt is None:
                    log(f"WARN  {tag}: missing source checkpoint in {src_dir}")
                    continue
                cmd = [
                    "uv", "run", "--no-sync", "python", str(SCRIPTS_DIR / "finetune_probe.py"),
                    "--checkpoint", str(ckpt),
                    "--probe", probe,
                    "--seed", str(seed),
                    "--num-steps", str(args.finetune_steps),
                    "--num-epochs", str(args.finetune_epochs),
                    "--num-envs", str(args.num_envs),
                    "--num-minibatches", str(args.num_minibatches),
                    "--lr", str(args.lr),
                    "--source-trial-attempts", str(trial_attempts),
                    "--out-dir", str(ft_dir),
                ]
                if is_solo:
                    cmd.append("--source-solo")
                if is_static:
                    cmd.append("--source-static")
                run_cmd(cmd, tag)

    # Phase 3: Full RQ1 + RQ2 Analysis, Multi-Attempt Probes, Tournament, Plots, Report
    run_cmd(["uv", "run", "--no-sync", "python", str(SCRIPTS_DIR / "analyze_rq1.py")], "analyze_rq1_rq2")
    log(f"=== ALL OVERNIGHT RQ1 + RQ2 EXPERIMENTS COMPLETE in {(time.perf_counter() - t_all)/3600:.2f} hours ===")


if __name__ == "__main__":
    main()
