# Sweeps

Each folder records one CARBS sweep, at `<algorithm>/<environment>/`, so the recipe's tuned values can be traced back to the trials that chose them:

- `multirun.yaml`: the sweep's configuration, including the search space it searched, without Hydra's machine-specific `runtime` section.
- `optimization_results.yaml`: every trial's number, score, cost (wall time in seconds) and settings, the best single trial, and `best_resampled`, the best configuration CARBS ran more than once, with each of its scores. The recipe uses `best_resampled`, since the best single trial is often a lucky seed.
- `carbs_<N>obs.pt`: CARBS's state after the last trial, which `hydra.sweeper.warm_start_from` can continue from.

The raw runs (metrics and logs of every trial) stay out of the repository.

| Sweep | Date | Trials | Best resampled | Best single trial |
|---|---|---|---|---|
| `ppo/gymnax/minatar/asterix` | 2026-12-17 | 100 | 16.1 (2 seeds) | 21.5 |
| `ppo/gymnax/minatar/breakout` | 2026-12-17 | 100 | 29.2 (3 seeds) | 30.2 |
| `ppo/gymnax/minatar/freeway` | 2026-12-17 | 100 | 63.4 (2 seeds) | 63.9 |
| `ppo/gymnax/minatar/space_invaders` | 2026-12-17 | 100 | 129.9 (2 seeds) | 136.1 |
| `reppo/brax/mujoco/ant` | 2026-12-17 | 100 | 7175 (2 seeds) | 7359 |

All ran on one RTX 5080 with `num_random_samples=8`, Ant one trial at a time and MinAtar two at a time in one process, before the sweeper refused that. Trials sharing a process share Hydra's global config, so a few MinAtar trials took another trial's seed or wrote their logs into its folder. Their settings and scores are still their own, since each trial's config object is separate. Seaquest has no record: gymnax no longer registers `Seaquest-MinAtar`, so all its trials failed. Freeway's first sweep scored nothing, since no environment finished a 2500-step episode within its budget; the recorded sweep is the rerun with Freeway's own search space.
