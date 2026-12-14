# MPI experiments

Scripts for the MPI experiments run on the ias Slurm cluster in December 2026. The runs themselves stay on ias under `~/mpi_sweep/`. They are too large for git.

## Scripts

| Script | What it does |
|---|---|
| `time_mpi.py`, `grid.sh` | Time one MPI update on a GPU for a dtype, world-model size, `jax.checkpoint` setting and imagination size. The first two `train` calls compile, so it averages the next three. |
| `sweep.sh`, `analyze.py` | Pendulum, single model: 4 rollout counts × 3 horizons × 5 seeds, 20k real steps. `analyze.py` reports the real steps to reach -200. |
| `diagnose.sh`, `diagnose.py`, `summarize_diagnosis.py` | Pendulum with a checkpoint every 200 steps. At every checkpoint, `diagnose.py` compares imagination with reality from on-policy states: the eval return, the actor's objective real against imagined, the multi-step observation error and the critic's overestimation. |
| `ensemble.sh`, `ensemble_packed.sh`, `compare.py` | Pendulum with an ensemble of 5, horizons 15 and 30: no penalty, and the learned penalty toward target disagreements 0.003, 0.01 and 0.03. The packed version runs 5 seeds on one GPU, because the student QOS allows 3 GPUs per user. |
| `cartpole.sh` | DMC cartpole swingup, single model, 100k real steps, 5 seeds per GPU. |
| `render_imagination.py` | Trains on Pendulum, then plots and animates the same policy in the real environment and in the world model from the same starts. |

The sbatch scripts expect the repository at `~/boonta-mpi` on ias, with `uv sync --no-dev --extra hangar --extra mujoco-playground --extra gymnax`. `diagnose.py` expects the ensemble version of MPI (commit `d4339f70` or later).

## Results so far

**Speed.** `SameStepAutoReset` runs CheetahRun's 200-step settling reset on every step, which costs 111 ms per step on an A5000 against 0.6 ms for a raw step. `PooledAutoReset` brings it to 0.68 ms. One-environment runs reach 20 to 1100 real SPS, depending on how much they imagine.

**Pendulum, single model** (256 to 16384 rollouts, horizons 5, 15 and 30, 5 seeds):
- More rollouts do not reduce the real steps to reach -200: about 3000 at horizon 15 and 4000 to 5000 at horizon 5, at every rollout count.
- Horizon 5 never collapses. At horizons 15 and 30, some seeds collapse after solving the task, at any rollout count.
- During most collapses the multi-step model error, the imagined-over-real gap of the actor's objective and the critic's overestimation all rise together. That is the signature of the policy exploiting model errors.

**Pendulum, ensemble of 5** (256 rollouts):
- Without any penalty, horizon 15 never collapses (0 of 76 checkpoints below -300, in all 5 seeds).
- Horizon 30 still collapses in some seeds, with or without the learned penalty.
- Late in training the disagreement settles at about 0.0035 to 0.004. So targets of 0.01 and 0.03 switch the penalty off, and 0.003, the only binding target, did not help at horizon 30. The members train on identical batches, so they probably agree on the same errors.

**Cartpole swingup, single model**: horizon 5 reaches 800 in 15k to 56k real steps and stays at 800 to 870. Horizon 15 reaches 800 in 11k to 24k, then degrades in most seeds, to 400 to 840.

## Next

1. Cartpole swingup with the ensemble and no penalty, at horizon 15.
2. A bootstrapped batch for each ensemble member, then Pendulum at horizon 30 again.
3. Cartpole with 4096 rollouts: array tasks 4 and 5 of `cartpole.sh`, cancelled to free GPUs.
