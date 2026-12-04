"""Analyze overnight RQ1 + RQ2 Life ablations:
- RQ1 behavioral plasticity fine-tuning curves (unseen `seeds` & `day_and_night` vs 0M scratch)
- RQ1 representation plasticity (dormant units %, Shannon effective rank, srank, weight L2 norm)
- Zero-shot generalization across 6 rules/probes + 5x5 round-robin tournament
- RQ2 multi-attempt in-context adaptation probes (Attempts 1..5, persistent MinGRU carry vs reset control)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

import oex
from boonta.utils import load_checkpoint
from hangar import recipes
from oex.environments.life import PLAYER_0, PLAYER_1

ROOT = Path("/home/farr/boonta/outputs/rq1_life")
ARTIFACTS = Path("/home/farr/.gemini/antigravity-cli/brain/7600b126-b8d4-4e09-ac75-623867ed6284")

CONDITIONS = ("static_solo", "dynamic_solo", "static_2p", "dynamic_2p", "dynamic_2p_trial")
COND_META = {
    "static_solo":      {"label": "Static + Solo",        "color": "#64748B", "static": True,  "solo": True,  "trial": 1},
    "dynamic_solo":     {"label": "Dynamic + Solo",       "color": "#3B9EE8", "static": False, "solo": True,  "trial": 1},
    "static_2p":        {"label": "Static + 2P",          "color": "#F59E42", "static": True,  "solo": False, "trial": 1},
    "dynamic_2p":       {"label": "Dynamic + 2P",         "color": "#E85D5D", "static": False, "solo": False, "trial": 1},
    "dynamic_2p_trial": {"label": "Dynamic + 2P (Trial)", "color": "#A78BFA", "static": False, "solo": False, "trial": 3},
    "scratch":          {"label": "Fresh Init (0M)",      "color": "#48BB78", "static": False, "solo": True,  "trial": 1},
}


def build_template(static: bool, solo: bool, trial_attempts: int = 1):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir="/home/farr/boonta/hangar/config", version_base=None):
        cfg = compose(
            config_name="train",
            return_hydra_config=True,
            overrides=[
                "algorithm=recurrent_ippo",
                "environment=oex/life",
                "environment/auto_reset=optimistic",
                "environment.num_envs=16",
                "environment.auto_reset.num_envs=16",
                "environment.auto_reset.ratio=4",
                f"+environment.kwargs.static={'true' if static else 'false'}",
                f"+environment.kwargs.solo={'true' if solo else 'false'}",
                f"+environment.trial_attempts={trial_attempts}",
                "logger=[file]",
            ],
        )
        HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    return podracer.algorithm, podracer.init(jax.random.key(0))


def list_step_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    latest_dir = run_dir / "checkpoints" / "latest"
    if not latest_dir.exists():
        return []
    return sorted(
        ((int(p.name), p) for p in latest_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda x: x[0],
    )


def collect_validation_batch(num_episodes: int = 32) -> tuple:
    env = oex.make("life")
    keys = jax.random.split(jax.random.key(9999), num_episodes)

    def rollout_one(k):
        k_i, k_l = jax.random.split(k)
        st, ts = env.init(k_i)

        def step_fn(carry, kt):
            s, _ = carry
            ka, ks = jax.random.split(kt)
            act = jax.random.randint(ka, (2,), 0, env.num_cells + 1)
            ns, nts = env.step(ks, s, act)
            return (ns, nts), (nts.observation, nts.reward, nts.done)

        _, (obs_seq, rew_seq, done_seq) = jax.lax.scan(step_fn, (st, ts), jax.random.split(k_l, 30))
        return obs_seq, rew_seq, done_seq

    obs_b, rew_b, done_b = jax.jit(jax.vmap(rollout_one))(keys)
    obs_seq = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), obs_b)
    return obs_seq, jnp.swapaxes(rew_b, 0, 1), jnp.swapaxes(done_b, 0, 1)


def representation_diagnostics(algo, params, val_obs, val_rew, val_done) -> dict:
    _, E, N = val_done.shape
    carry = algo.network.initialize_carry(jax.random.key(0), (E, N, 1))
    (_, _), state_vars = algo.network.apply(
        params,
        val_obs,
        None,
        val_rew,
        val_done,
        carry=carry,
        temperature=1.0,
        mutable=["intermediates"],
    )
    feats = np.asarray(state_vars["intermediates"]["features"], dtype=np.float64)
    Z = feats.reshape(-1, feats.shape[-1])

    unit_scores = np.mean(np.abs(Z), axis=0)
    norm_scores = unit_scores / (np.mean(unit_scores) + 1e-12)
    dormant_frac = float(np.mean(norm_scores < 0.01))

    Zc = Z - Z.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    sv2 = sv ** 2
    p = sv2 / (sv2.sum() + 1e-12)
    shannon_erank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    srank_99 = int(np.searchsorted(np.cumsum(p), 0.99) + 1)

    leaves = jax.tree.leaves(params)
    l2_norm = float(np.sqrt(sum(float(np.sum(np.asarray(x, dtype=np.float64) ** 2)) for x in leaves)))

    return {
        "dormant_frac": dormant_frac,
        "shannon_erank": shannon_erank,
        "srank_99": srank_99,
        "param_l2": l2_norm,
    }


def make_match_runner(algo, env, temperature: float = 0.25):
    @jax.jit
    def play_batch(params0, params1, keys, use_random_p1: bool):
        def play_one(key):
            k_i, k_l = jax.random.split(key)
            st, ts = env.init(k_i)
            c0 = algo.network.initialize_carry(jax.random.key(0), (1, 1, 1))
            c1 = algo.network.initialize_carry(jax.random.key(1), (1, 1, 1))

            def body(carry_t, kt):
                s, pts, c_0, c_1 = carry_t
                k0, k1, kr, ks = jax.random.split(kt, 4)

                o0 = jax.tree.map(lambda x: x[None, None, 0:1, ...], pts.observation)
                nc0, (d0, _) = algo.network.apply(
                    params0, o0, None, pts.reward[None, None, 0:1], pts.done[None, None, 0:1],
                    carry=c_0, temperature=temperature,
                )
                a0 = d0.sample(seed=k0)[0, 0, 0]

                o1 = jax.tree.map(lambda x: x[None, None, 1:2, ...], pts.observation)
                nc1, (d1, _) = algo.network.apply(
                    params1, o1, None, pts.reward[None, None, 1:2], pts.done[None, None, 1:2],
                    carry=c_1, temperature=temperature,
                )
                a1_net = d1.sample(seed=k1)[0, 0, 0]

                mask1 = env.action_mask(s)[1].astype(jnp.float32)
                p1_probs = mask1 / jnp.maximum(mask1.sum(), 1.0)
                a1_rand = jax.random.choice(kr, env.num_cells + 1, p=p1_probs)
                a1 = jnp.where(use_random_p1, a1_rand, a1_net)

                ns, nts = env.step(ks, s, jnp.array([a0, a1], dtype=jnp.int32))
                return (ns, nts, nc0, nc1), nts.reward[0]

            (final_st, _, _, _), rews = jax.lax.scan(
                body, (st, ts, c0, c1), jax.random.split(k_l, env.max_steps)
            )
            return rews[-1], jnp.sum(final_st.grid == PLAYER_0), jnp.sum(final_st.grid == PLAYER_1)

        return jax.vmap(play_one)(keys)

    return play_batch


def make_rq2_multi_attempt_runner(algo, env_2p, num_attempts: int = 5, temperature: float = 0.25):
    """RQ2 Multi-Attempt In-Context Probe (zero weight updates!).

    Runs `num_attempts` consecutive episodes on the exact same unseen probe rule + start layout
    against a random opponent. When `keep_carry=True`, the MinGRU carry AND previous attempt's
    terminal reward persist across attempt boundaries (`done=False` between attempts); when
    `keep_carry=False`, carry resets between attempts (control).
    Returns per-attempt (win_rate, red_cells) arrays of shape (num_trials, num_attempts).
    """

    @jax.jit
    def eval_trials(params, trial_keys, keep_carry: bool):
        def run_trial(t_key):
            k_init, k_attempts = jax.random.split(t_key)
            fresh_carry = algo.network.initialize_carry(jax.random.key(0), (1, 1, 1))
            attempt_keys = jax.random.split(k_attempts, num_attempts)

            def run_attempt(outer_carry, a_idx_and_key):
                c0, prev_term_rew = outer_carry
                a_idx, a_key = a_idx_and_key
                st, ts = env_2p.init(k_init)
                # Keep carry & carry forward previous attempt's outcome if keep_carry & attempt > 0
                use_persisted = keep_carry & (a_idx > 0)
                c0_start = jax.tree.map(
                    lambda cur, fr: jnp.where(use_persisted, cur, fr), c0, fresh_carry
                )
                init_rew = jnp.where(use_persisted, prev_term_rew, jnp.float32(0.0))
                init_done = jnp.where(use_persisted, jnp.bool_(False), jnp.bool_(True))
                ts = ts.replace(
                    reward=ts.reward.at[0].set(init_rew),
                    terminated=jnp.full_like(ts.terminated, init_done),
                )

                def step_body(inner, kt):
                    s, pts, c = inner
                    k0, kr, ks = jax.random.split(kt, 3)
                    o0 = jax.tree.map(lambda x: x[None, None, 0:1, ...], pts.observation)
                    nc, (d0, _) = algo.network.apply(
                        params, o0, None, pts.reward[None, None, 0:1], pts.done[None, None, 0:1],
                        carry=c, temperature=temperature,
                    )
                    a0 = d0.sample(seed=k0)[0, 0, 0]
                    mask1 = env_2p.action_mask(s)[1].astype(jnp.float32)
                    p1_probs = mask1 / jnp.maximum(mask1.sum(), 1.0)
                    a1 = jax.random.choice(kr, env_2p.num_cells + 1, p=p1_probs)
                    ns, nts = env_2p.step(ks, s, jnp.array([a0, a1], dtype=jnp.int32))
                    return (ns, nts, nc), nts.reward[0]

                (final_st, _, c_end), rews = jax.lax.scan(
                    step_body, (st, ts, c0_start), jax.random.split(a_key, env_2p.max_steps)
                )
                term_r = rews[-1]
                red_cells = jnp.sum(final_st.grid == PLAYER_0).astype(jnp.float32)
                win = (term_r > 0.5).astype(jnp.float32)
                return (c_end, term_r), (win, red_cells)

            _, (wins, cells) = jax.lax.scan(
                run_attempt,
                (fresh_carry, jnp.float32(0.0)),
                (jnp.arange(num_attempts), attempt_keys),
            )
            return wins, cells

        return jax.vmap(run_trial)(trial_keys)

    return eval_trials


def main():
    summary: dict = {
        "lifetimes": {},
        "finetune": {},
        "representation": {},
        "zero_shot": {},
        "tournament": {},
        "rq2_in_context": {},
    }

    # 1. Lifetime training curves
    for cond in CONDITIONS:
        runs = []
        for s_dir in sorted((ROOT / "lifetimes" / cond).glob("seed_*")):
            m_path = s_dir / "metrics.npz"
            if not m_path.exists():
                continue
            d = np.load(m_path)
            entry = {"seed": s_dir.name, "steps": d["steps"].tolist()}
            for k in ("info/total_cells", "info/births", "training/episode_return", "actor/entropy", "critic/explained_variance", "monitor/SPS"):
                if k in d.files:
                    arr = np.asarray(d[k], dtype=float)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=tuple(range(1, arr.ndim)))
                    entry[k] = [None if np.isnan(x) else float(x) for x in arr]
            runs.append(entry)
        summary["lifetimes"][cond] = runs

    # 2. Behavioral plasticity fine-tuning curves
    for probe_dir in sorted((ROOT / "finetune").glob("*")):
        if not probe_dir.is_dir():
            continue
        probe = probe_dir.name
        summary["finetune"][probe] = {}
        for cond in (*CONDITIONS, "scratch"):
            c_dir = probe_dir / cond
            if not c_dir.exists():
                continue
            summary["finetune"][probe][cond] = [
                json.loads(p.read_text()) for p in sorted(c_dir.glob("seed_*/finetune_curve.json"))
            ]

    # 3. Representation diagnostics + checkpoints
    algo_2p, tpl_2p = build_template(static=False, solo=False, trial_attempts=1)
    _, tpl_solo = build_template(static=False, solo=True, trial_attempts=1)
    _, tpl_trial = build_template(static=False, solo=False, trial_attempts=3)
    val_obs, val_rew, val_done = collect_validation_batch(num_episodes=32)

    final_params: dict[str, list] = {c: [] for c in CONDITIONS}
    scratch_diag = representation_diagnostics(algo_2p, tpl_2p.algorithm_state.params, val_obs, val_rew, val_done)
    summary["representation"]["scratch"] = [{"step": 0, **scratch_diag}]

    for cond in CONDITIONS:
        meta = COND_META[cond]
        tpl = tpl_trial if meta["trial"] > 1 else (tpl_solo if meta["solo"] else tpl_2p)
        cond_diags = []
        for s_dir in sorted((ROOT / "lifetimes" / cond).glob("seed_*")):
            ckpts = list_step_checkpoints(s_dir)
            if not ckpts:
                continue
            idxs = sorted({0, len(ckpts) // 3, (2 * len(ckpts)) // 3, len(ckpts) - 1})
            seed_series = []
            for idx in idxs:
                step_num, ckpt_path = ckpts[idx]
                restored = load_checkpoint(str(ckpt_path), tpl)
                p = restored.algorithm_state.params
                diag = representation_diagnostics(algo_2p, p, val_obs, val_rew, val_done)
                seed_series.append({"step": step_num, **diag})
                if idx == len(ckpts) - 1:
                    final_params[cond].append(p)
            cond_diags.append({"seed": s_dir.name, "series": seed_series})
        summary["representation"][cond] = cond_diags

    # 4. Zero-Shot Generalization & RQ2 Multi-Attempt In-Context Probes (Attempts 1..5!)
    eval_keys = jax.random.split(jax.random.key(4242), 128)
    rq2_keys = jax.random.split(jax.random.key(7777), 96)
    probe_list = ("conway", "highlife", "day_and_night", "maze_life", "seeds", "fortress")

    for pname in probe_list:
        env_2p = oex.make("life", static=True) if pname == "conway" else oex.make("life", probe=pname)
        match_fn = make_match_runner(algo_2p, env_2p)
        rq2_fn = make_rq2_multi_attempt_runner(algo_2p, env_2p, num_attempts=5)

        summary["zero_shot"][pname] = {}
        summary["rq2_in_context"][pname] = {}
        for cond in CONDITIONS:
            if not final_params[cond]:
                continue
            wins_zs = []
            pers_wins_all, pers_cells_all = [], []
            ctrl_wins_all, ctrl_cells_all = [], []
            for p in final_params[cond]:
                r, _, _ = match_fn(p, p, eval_keys, True)
                wins_zs.append(float((np.asarray(r) > 0.5).mean()))

                pw, pc = rq2_fn(p, rq2_keys, True)
                cw, cc = rq2_fn(p, rq2_keys, False)
                pers_wins_all.append(np.asarray(pw).mean(axis=0))
                pers_cells_all.append(np.asarray(pc).mean(axis=0))
                ctrl_wins_all.append(np.asarray(cw).mean(axis=0))
                ctrl_cells_all.append(np.asarray(cc).mean(axis=0))

            summary["zero_shot"][pname][cond] = {
                "win_vs_random_mean": float(np.mean(wins_zs)),
                "win_vs_random_std": float(np.std(wins_zs)),
            }
            pw_m = np.mean(pers_wins_all, axis=0)
            cw_m = np.mean(ctrl_wins_all, axis=0)
            pc_m = np.mean(pers_cells_all, axis=0)
            cc_m = np.mean(ctrl_cells_all, axis=0)
            summary["rq2_in_context"][pname][cond] = {
                "persistent_win": pw_m.tolist(),
                "reset_win": cw_m.tolist(),
                "persistent_cells": pc_m.tolist(),
                "reset_cells": cc_m.tolist(),
                "delta_a5_minus_a1_win": float(pw_m[-1] - pw_m[0]),
                "delta_persistent_minus_reset_a5_win": float(pw_m[-1] - cw_m[-1]),
            }

    # 5. Round-Robin Tournament on Conway & HighLife
    for tname, env_t in [("conway", oex.make("life", static=True)), ("highlife", oex.make("life", probe="highlife"))]:
        match_fn = make_match_runner(algo_2p, env_t)
        matrix = {}
        for c0 in CONDITIONS:
            matrix[c0] = {}
            for c1 in CONDITIONS:
                if not final_params[c0] or not final_params[c1]:
                    continue
                scores = []
                for p0 in final_params[c0]:
                    for p1 in final_params[c1]:
                        r, _, _ = match_fn(p0, p1, eval_keys[:64], False)
                        r_np = np.asarray(r)
                        scores.append(float((r_np > 0.5).mean() + 0.5 * (np.abs(r_np) < 0.5).mean()))
                matrix[c0][c1] = float(np.mean(scores))
        summary["tournament"][tname] = matrix

    (ROOT / "rq1_summary.json").write_text(json.dumps(summary, indent=2))

    # 6. Publication-grade 3x2 figure covering BOTH RQ1 & RQ2!
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 2, figsize=(14, 14), facecolor="#111319")
    for ax in axes.flat:
        ax.set_facecolor("#181A21")
        ax.grid(alpha=0.18, color="#64748B")

    # Panel A & B: RQ1 Behavioral Plasticity Fine-Tuning
    for ax, probe, title in [
        (axes[0, 0], "seeds", "A. RQ1 Plasticity: Fine-Tuning on Unseen Seeds (B2/S)"),
        (axes[0, 1], "day_and_night", "B. RQ1 Plasticity: Fine-Tuning on Unseen Day & Night"),
    ]:
        for cond in (*CONDITIONS, "scratch"):
            runs = summary["finetune"].get(probe, {}).get(cond, [])
            if not runs:
                continue
            xs = np.array([r["steps"] for r in runs[0]["history"]]) / 1e6
            ys = np.array([[r.get("info/total_cells", np.nan) for r in run["history"]] for run in runs])
            m, s = np.nanmean(ys, axis=0), np.nanstd(ys, axis=0)
            col = COND_META[cond]["color"]
            ls = "--" if cond == "scratch" else "-"
            ax.plot(xs, m, label=COND_META[cond]["label"], color=col, lw=2.2, ls=ls)
            ax.fill_between(xs, m - s, m + s, color=col, alpha=0.14)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Fine-tuning steps (M)")
        ax.set_ylabel("Surviving Cells (Solo)")
        ax.legend(frameon=False, fontsize=8.5)

    # Panel C: RQ1 Representation Plasticity (Effective Rank)
    ax = axes[1, 0]
    for cond in CONDITIONS:
        entries = summary["representation"].get(cond, [])
        if not entries:
            continue
        xs = np.array([p["step"] for p in entries[0]["series"]]) / 1e6
        ys = np.array([[p["shannon_erank"] for p in e["series"]] for e in entries])
        m, s = ys.mean(axis=0), ys.std(axis=0)
        col = COND_META[cond]["color"]
        ax.plot(xs, m, "-o", label=COND_META[cond]["label"], color=col, lw=2.2, ms=5)
        ax.fill_between(xs, m - s, m + s, color=col, alpha=0.14)
    ax.axhline(scratch_diag["shannon_erank"], color="#48BB78", ls="--", lw=1.5, label="Fresh Init (0M)")
    ax.set_title("C. RQ1 Representation Effective Rank Over Lifetime", fontsize=11, fontweight="bold")
    ax.set_xlabel("Lifetime training steps (M)")
    ax.set_ylabel("Shannon Effective Rank (MinGRU)")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel D: Zero-Shot Transfer across Unseen B/S Probes
    ax = axes[1, 1]
    x_pos = np.arange(len(probe_list))
    w_bar = 0.15
    for idx, cond in enumerate(CONDITIONS):
        vals = [summary["zero_shot"].get(p, {}).get(cond, {}).get("win_vs_random_mean", 0.0) * 100 for p in probe_list]
        ax.bar(x_pos + (idx - 2.0) * w_bar, vals, width=w_bar, label=COND_META[cond]["label"], color=COND_META[cond]["color"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(probe_list, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Win Rate vs. Random (%)")
    ax.set_title("D. Zero-Shot Transfer Across Unseen B/S Probes", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    # Panel E: RQ2 Multi-Attempt In-Context Adaptation on Seeds (B2/S)
    ax = axes[2, 0]
    attempts_x = np.arange(1, 6)
    for cond in CONDITIONS:
        info = summary["rq2_in_context"].get("seeds", {}).get(cond)
        if not info:
            continue
        col = COND_META[cond]["color"]
        ax.plot(attempts_x, np.array(info["persistent_win"]) * 100, "-o", color=col, lw=2.2, label=f"{COND_META[cond]['label']} (keep carry)")
        ax.plot(attempts_x, np.array(info["reset_win"]) * 100, ":", color=col, lw=1.4, alpha=0.6)
    ax.set_xticks(attempts_x)
    ax.set_xlabel("Attempt # (Zero Weight Updates)")
    ax.set_ylabel("Win Rate vs. Random (%)")
    ax.set_title("E. RQ2 In-Context Probe: Attempts 1→5 on Unseen Seeds (B2/S)", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    # Panel F: RQ2 Multi-Attempt Mean Surviving Cells across ALL 5 Unseen Probes
    ax = axes[2, 1]
    unseen_only = ("highlife", "day_and_night", "maze_life", "seeds", "fortress")
    for cond in CONDITIONS:
        pers_list = [summary["rq2_in_context"][p][cond]["persistent_cells"] for p in unseen_only if cond in summary["rq2_in_context"].get(p, {})]
        ctrl_list = [summary["rq2_in_context"][p][cond]["reset_cells"] for p in unseen_only if cond in summary["rq2_in_context"].get(p, {})]
        if not pers_list:
            continue
        col = COND_META[cond]["color"]
        ax.plot(attempts_x, np.mean(pers_list, axis=0), "-o", color=col, lw=2.2, label=f"{COND_META[cond]['label']} (keep)")
        ax.plot(attempts_x, np.mean(ctrl_list, axis=0), ":", color=col, lw=1.4, alpha=0.6)
    ax.set_xticks(attempts_x)
    ax.set_xlabel("Attempt # (Zero Weight Updates)")
    ax.set_ylabel("Mean Surviving Red Cells")
    ax.set_title("F. RQ2 In-Context Probe: Mean Across All 5 Unseen Probes", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("RQ1 (Plasticity) & RQ2 (In-Context Adaptation) on oex/life — SpatialLifeNetwork (3 Seeds)", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig_path = ROOT / "rq1_rq2_life_results.png"
    fig.savefig(fig_path, dpi=180, facecolor=fig.get_facecolor())
    shutil.copy2(fig_path, ARTIFACTS / "rq1_rq2_life_results.png")

    # 7. Crisp Markdown Report
    lines = ["# RQ1 & RQ2 Overnight Ablation Report — `oex/life` (SpatialLifeNetwork)\n"]
    lines.append("## 1. RQ1 Behavioral Plasticity (Fine-Tuning on Unseen `B/S` Rules, Solo)\n")
    for probe in ("seeds", "day_and_night"):
        lines.append(f"### Probe: `{probe}`")
        lines.append("| Pretraining Regime | Early (10M) Cells | Final (40M) Cells | Mean AUC | vs. Fresh Init |")
        lines.append("|---|---:|---:|---:|---:|")
        scratch_runs = summary["finetune"].get(probe, {}).get("scratch", [])
        scratch_final = np.mean([r["history"][-1].get("info/total_cells", 0.0) for r in scratch_runs]) if scratch_runs else 1.0
        for cond in (*CONDITIONS, "scratch"):
            runs = summary["finetune"].get(probe, {}).get(cond, [])
            if not runs:
                continue
            early = np.mean([r["history"][min(1, len(r["history"]) - 1)].get("info/total_cells", 0.0) for r in runs])
            final = np.mean([r["history"][-1].get("info/total_cells", 0.0) for r in runs])
            final_std = np.std([r["history"][-1].get("info/total_cells", 0.0) for r in runs])
            auc = np.mean([np.mean([h.get("info/total_cells", 0.0) for h in r["history"]]) for r in runs])
            ratio = final / max(scratch_final, 1e-6)
            lines.append(f"| {COND_META[cond]['label']} | {early:.1f} | {final:.1f} ± {final_std:.1f} | {auc:.1f} | {ratio:.2f}× |")
        lines.append("")

    lines.append("## 2. RQ1 Representation Plasticity at End of Lifetime (300M Steps)\n")
    lines.append("| Regime | Dormant Units (<1%) | Shannon Effective Rank | srank (99%) | Param L2 Norm |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| Fresh Init (0M) | {scratch_diag['dormant_frac']*100:.1f}% | {scratch_diag['shannon_erank']:.1f} | {scratch_diag['srank_99']} | {scratch_diag['param_l2']:.1f} |")
    for cond in CONDITIONS:
        entries = summary["representation"].get(cond, [])
        if not entries:
            continue
        finals = [e["series"][-1] for e in entries]
        lines.append(
            f"| {COND_META[cond]['label']} | {np.mean([f['dormant_frac'] for f in finals])*100:.1f}% "
            f"| {np.mean([f['shannon_erank'] for f in finals]):.1f} "
            f"| {np.mean([f['srank_99'] for f in finals]):.1f} "
            f"| {np.mean([f['param_l2'] for f in finals]):.1f} |"
        )
    lines.append("")

    lines.append("## 3. RQ2 Multi-Attempt In-Context Adaptation (Zero Weight Updates, Persistent Carry vs. Reset Control)\n")
    lines.append("| Regime | Seeds A1 → A5 Win% | Seeds Δ(Persist−Reset) | All-5 Unseen A1 → A5 Cells | All-5 Δ(Persist−Reset) Cells |")
    lines.append("|---|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        sd = summary["rq2_in_context"].get("seeds", {}).get(cond)
        pers_c = [summary["rq2_in_context"][p][cond]["persistent_cells"] for p in unseen_only if cond in summary["rq2_in_context"].get(p, {})]
        ctrl_c = [summary["rq2_in_context"][p][cond]["reset_cells"] for p in unseen_only if cond in summary["rq2_in_context"].get(p, {})]
        if not sd or not pers_c:
            continue
        pm = np.mean(pers_c, axis=0)
        cm = np.mean(ctrl_c, axis=0)
        lines.append(
            f"| {COND_META[cond]['label']} | {sd['persistent_win'][0]*100:.1f}% → {sd['persistent_win'][-1]*100:.1f}% "
            f"| {sd['delta_persistent_minus_reset_a5_win']*100:+.1f}% "
            f"| {pm[0]:.1f} → {pm[-1]:.1f} | {pm[-1] - cm[-1]:+.2f} |"
        )
    lines.append("")

    lines.append("## 4. Zero-Shot Win Rate vs. Random (%)\n")
    lines.append("| Regime | Conway | HighLife | Day & Night | Maze | Seeds | Fortress |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        row_s = [f"{summary['zero_shot'].get(p, {}).get(cond, {}).get('win_vs_random_mean', 0.0)*100:.1f}%" for p in probe_list]
        lines.append(f"| {COND_META[cond]['label']} | " + " | ".join(row_s) + " |")
    lines.append("")

    lines.append("## 5. Round-Robin Head-to-Head Score (Conway `B3/S23`, Row vs. Col)\n")
    lines.append("| Red \\ Blue | " + " | ".join(COND_META[c]["label"] for c in CONDITIONS) + " |")
    lines.append("|---|" + "---:|" * len(CONDITIONS))
    tmat = summary["tournament"].get("conway", {})
    for c0 in CONDITIONS:
        vals = [f"{tmat.get(c0, {}).get(c1, 0.0)*100:.1f}%" for c1 in CONDITIONS]
        lines.append(f"| {COND_META[c0]['label']} | " + " | ".join(vals) + " |")

    report_path = ROOT / "rq1_rq2_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    shutil.copy2(report_path, ARTIFACTS / "rq1_rq2_report.md")
    print(f"[DONE] Saved {fig_path} and {report_path}")


if __name__ == "__main__":
    main()
