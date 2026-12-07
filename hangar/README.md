# hangar

`hangar` turns a Hydra config into a training run. `train.py` asks `recipes.make` for a podracer built by the recipe that serves the chosen algorithm and environment, trains it, and logs the results. `evaluate.py` builds the same podracer, loads a checkpoint into it and evaluates it.

## Run

`hangar` needs Hydra and OmegaConf, which come with the `hangar` extra: `uv sync --extra hangar` installs them, along with what a run uses to monitor itself and show the dashboard. The example below also needs the `gymnax` extra, so install `uv sync --extra hangar --extra gymnax`. Every config group that needs more says which extra in [Install](../README.md#install).

```bash
uv run boonta train algorithm=ppo environment=gymnax/minatar/breakout
```

`boonta train` runs `hangar/train.py` and `boonta evaluate checkpoint=<run or checkpoint directory>` runs `hangar/evaluate.py`; the first reads `config/train.yaml` and the second reads `config/evaluate.yaml`, and both take the same algorithm, environment and curriculum overrides. Evaluation runs at least `num_episodes` full episodes, in rollouts of `environment.num_envs` episodes. Both default to 64 whatever the environment trains with, so a default evaluation is one rollout, and it logs one result at the checkpoint's step. Without `checkpoint`, it plays the untrained policy that `boonta train` starts from with the same seed and podracer, and a training run with the checkpoint artisan saves that policy at step 0 as well, so every logged point of a learning curve can be evaluated afterwards. Hydra resolves the config relative to the scripts, so they work from any directory, and an installed package gets the same command. A run trains one seed. Each of its `num_epochs` epochs runs the same whole number of updates, as many as fit in `num_steps` (an update is the podracer's `batch_size` steps), and the logged step count is exactly what ran. It writes to `outputs/<date>/<time>-<array id>/`, or to `outputs/<job id>-<array id>/` inside a SLURM job; `boonta evaluate` writes there too, so set `hydra.run.dir=${checkpoint}/evaluation` to keep its videos and metrics beside the checkpoint.

| Override | Effect |
| --- | --- |
| `seed=3` | Seed of the run: 0 by default, the trial number in a multirun |
| `num_steps=100_000_000` | Environment steps in total |
| `num_epochs=50` | Train and log cycles the steps are split into |
| `checkpoint=<path>` | Start from a run directory (its latest checkpoint) or from a checkpoint step directory, continuing at the checkpoint's epoch. `checkpoint=<host>:<path>` pulls it over ssh first, with a host from `~/.ssh/config` and rsync or scp, into `~/.cache/boonta/checkpoints` (`BOONTA_CACHE` moves it), and a later call reuses the copy |

### Several machines

`num_processes` above 1 runs one training across that many processes. Set it to the total count, machines times tasks per machine, and launch one task per GPU, for example `srun --nodes=2 --ntasks-per-node=4 uv run boonta train num_processes=8`. `train.py` then calls `jax.distributed.initialize()`, which finds each task's rank and the coordinator through SLURM, Open MPI or JAX's coordinator variables. A count that does not match what the launcher started fails or hangs until it times out. `anakin` and `quadinaros` shard over every device of every task. All tasks write to one directory, `outputs/<job id>-<array id>/`. Process 0 alone prints the brief and runs the file, dashboard and wandb loggers. Every process takes part in an orbax checkpoint save. `sebulba` still runs on one machine.

## Config groups

| Group | Choices | Default |
| --- | --- | --- |
| `algorithm` | the files in `config/algorithm/` | `ppo` |
| `environment` | paths under `config/environment/`, for example `gymnax/minatar/breakout` | `gymnax/minatar/breakout` |
| `podracer` | `anakin` (on-policy), `sebulba` (actor/learner split), `quadinaros` (offline) | `anakin` |
| `logger` | `dashboard`, `file`, `wandb`, `orbax` | `dashboard` |
| `artisan` | `checkpoint`, `render` (plays the first environment greedily each epoch and draws it as a GIF; needs an environment with `render`), `transcript` | none |
| `optimizer` | `adam`, `adamw`, `muon`; one per network for SAC, REPPO and IQL, as `optimizer@actor_optimizer=...` | picked by the recipe, usually `adam` |
| `optimizer/schedule` | `constant`, `cosine`, `linear`, `warmup_cosine`: the learning rate, from `lr` over `gradient_steps` | picked by the recipe, usually `constant` |
| `optimizer/transforms` | lists of gradient transformations chained before the optimizer, from `clip_by_global_norm` (clips to `max_grad_norm`), `clip`, `zero_nans` and `add_noise`, such as `[zero_nans,clip_by_global_norm]` or `[]` | picked by the recipe, usually `[clip_by_global_norm]` |
| `torso`, `stack`, `cell` | recurrent network parts | set by the recurrent algorithms |
| `buffer` | `transition`, `trajectory`, `episode`, `prioritised_episode` (the last two need `buffer.sample_sequence_length`) | set by the replay algorithms |
| `curriculum` | `default`, and `plr` where a recipe tunes it for the environment | `default` |
| `intrinsic_reward` | `rnd`, on recipes that take it (PPO on MinAtar) | none |
| `dataset` | offline datasets (`minari/mujoco/expert`, `kinetix/offline_m`, `kinetix/offline_s`); a Minari dataset with `dataset.kwargs.pool_size` above 0 streams random whole episodes in pools of that many transitions | none |
| `scoring` | `best`, `final`, `mean`: how a run's returns become its score for a sweeper | `best` |
| `search_space` | the sweepers' search spaces, `<algorithm>/<environment>` | picked by the recipe |
| `recipe` | `<algorithm>/<environment>/<curriculum>`, stored by the recipes in Python | picked from `algorithm`, `environment` and `curriculum` |

Loggers and artisans combine as lists, for example `logger=[file,wandb] artisan=[checkpoint]`. Saving checkpoints to disk takes both the `checkpoint` artisan and the `orbax` logger.

## Recipes

`train.yaml` picks the recipe with `recipe: ${algorithm}/${environment}/${curriculum}`. Each recipe module stores one such config, from Python, for every environment and curriculum it serves, holding its hyperparameters and its knobs. A combination no recipe serves fails while Hydra composes, for example `Could not find 'recipe/dqn/brax/mujoco/ant/default'`, and so does a group the recipe does not take, such as `intrinsic_reward=rnd` with DQN. Knobs of the recipe itself are set under `recipe`, such as `recipe.encoder=linear` for recurrent PPO on MinAtar, and Hydra checks their names and types. `recipes.make(cfg)` calls the recipe and hands what it returns to the podracer. [`recipes/README.md`](recipes/README.md) shows how to write one.

## Sweeps

`hydra/sweeper=carbs` turns a multirun into a CARBS search in which every trial is one run, seeded with its trial number unless you set `seed`. A grid multirun is unaffected:

```bash
uv run boonta train -m hydra/sweeper=carbs algorithm=ippo environment=dune_sea/connectx
uv run boonta train -m algorithm=ippo environment=dune_sea/connectx seed=0,1,2
```

The search space is `config/search_space/<algorithm>/<environment>.yaml`, which the recipe names with `search_space=`, so the ConnectX recipe picks `search_space/ippo/dune_sea/connectx.yaml`. Each file starts with `# @package search_space` and holds only the parameters. Each parameter is a config key with a `distribution` (`uniform`, `int_uniform`, `uniform_pow2`, `log_normal`, `logit_normal`), a `min` and a `max`, and optionally a `center`, a `scale` and a `rounding_factor`. An algorithm-wide space goes in `search_space/<algorithm>.yaml`, and an environment's space builds on it by listing `/search_space/<algorithm>` before `_self_` in its defaults. Every run carries its space as plain data in the top-level `search_space` key, which only the CARBS sweeper reads: its `params` default to `${oc.select:search_space,null}`. Keys set under `hydra.sweeper.params` in a config are merged on top, and `++hydra.sweeper.params={...}` replaces the space.

The sweeper is the `hydra_carbs_sweeper` plugin in `hydra_plugins/` at the repository root. It needs `carbs`, which, with the `submitit` launcher, comes from the `sweep` dependency group; the `slurmpilot` launcher comes from the `slurm` extra (`uv sync --extra hangar --extra slurm`). Its settings live under `hydra.sweeper`: `n_trials` (default 100), `n_jobs` (trials in flight at once, 1), `num_random_samples` (4), `resample_frequency` (5), `max_failure_rate` (1.0), `max_suggestion_cost`, `seed` (0), and `warm_start_from`, an earlier sweep directory or CARBS checkpoint to start from. It runs trials in worker threads. The default `dashboard` logger works there, but with `n_jobs` above 1 several dashboards draw over one terminal, so pick `logger=file` then.

Pick a launcher as usual, for example `hydra/launcher=submitit_local` or `hydra/launcher=submitit/ias` (in `config/hydra/launcher/`). The ConnectX sweep is:

```bash
uv sync --extra hangar --group sweep
uv run boonta train -m hydra/sweeper=carbs algorithm=ippo environment=dune_sea/connectx \
    hydra.sweeper.n_trials=1024 hydra.sweeper.num_random_samples=16 hydra.sweeper.resample_frequency=16 \
    hydra.sweeper.max_failure_rate=0.5 hydra.sweeper.max_suggestion_cost=900 \
    logger=[file,orbax] loggers.orbax.max_to_keep=1 ++loggers.orbax.best=false \
    +artisan=[checkpoint] scoring=final \
    hydra/launcher=submitit_local hydra.launcher.gpus_per_node=1 hydra.launcher.timeout_min=30
```

Results go to `sweeps/<algorithm>/<environment>/<time>/`.

Finished sweeps are recorded in `hangar/sweeps/` under the same path: copy `multirun.yaml`, `optimization_results.yaml` and the latest `carbs/carbs_experiment/carbs_<N>obs.pt` from the sweep dir.

### Population-based training

`hydra/sweeper=pbt` runs [population-based training](https://arxiv.org/abs/1711.09846) over the same search space, one generation at a time. It needs nothing beyond `hangar`:

```bash
uv run boonta train -m hydra/sweeper=pbt algorithm=ppo environment=gymnax/minatar/breakout \
    logger=file
```

Each member starts from values drawn from the space: uniformly, on a log scale for `log_normal`, on a logit scale for `logit_normal`, and over the powers of two for `uniform_pow2`. `center` and `scale` are not used. Each generation launches every member's `seeds` runs through the launcher. Every run writes to `<sweep dir>/generation_<g>/member_<m>/seed_<s>`.

The plugin knows nothing about boonta. It takes three settings that say how to drive a run, and `config/hydra/sweeper/pbt.yaml` fills them in on top of the plugin's `pbt_schema`:

| Setting | In hangar | Meaning |
|---|---|---|
| `budget_variable` | `{num_steps: ${num_steps}, num_epochs: ${num_epochs}}` | each key that sets a run's budget, with its value for the full run |
| `checkpoint` | `checkpoint` | the key that receives the parent's run dir when a member resumes |
| `overrides` | see below | overrides added to every job |

Generation `g` of `G` sets each budget key to its full-run value times `(g + 1) / G`, so `generations` must divide every value. In hangar a generation's run plans `(g + 1) / G` of the steps over `(g + 1) / G` of the epochs, which keeps the steps per epoch of the full run. A member resuming from its parent's checkpoint continues at the checkpoint's epoch and runs to the end of its plan. A learning-rate schedule built from `num_steps` is planned anew in every generation, so it restarts or jumps at each one.

Hangar's `overrides` are `scoring=final`, `+artisan@artisans.checkpoint=checkpoint`, `+logger@loggers.orbax=orbax`, `++loggers.orbax.max_to_keep=1` and `++loggers.orbax.best=false`. So every run scores its last epoch and adds the `checkpoint` artisan and an `orbax` logger to whatever artisans and loggers it already has. The logger writes to its default `${hydra:runtime.output_dir}/checkpoints`, which is the run's own dir, and keeps only the latest checkpoint, the generation's last epoch. The next generation passes that run dir as `checkpoint=`, which resolves to `checkpoints/latest`. A command-line override of any key the sweeper sets is dropped from every job, and the budget keys take their full-run values from the command line. The checkpointer saves only `algorithm_state` by default, so a resumed run starts its environments afresh. On `anakin` with JAX environments, `++artisans.checkpoint.fields=[algorithm_state,environment_state,timestep]` also carries the environments, and adding `pit_state` carries a curriculum's own state, such as the league's pool and payoffs or PLR's level buffer. Sweep jobs are seeded by job number, so a member's generations still differ in their random keys. A member's fitness is the mean score of its seeds. The worst `fraction` of members, rounded up and at most half, each pick one of as many best members. A loser copies its pick when the gap in mean exceeds `threshold` pooled standard errors. A copier takes the winner's checkpoints seed by seed. It redraws each parameter from the space with probability `resample_probability`. Otherwise it multiplies a continuous or integer parameter by one of `factors` and clips it to `[min, max]`, and it moves a `uniform_pow2` parameter to the neighbouring power of two. Members that copy nothing keep their parameters. A member whose runs all scored nothing copies regardless of the gap. Selection and exploration follow Ray Tune's `PopulationBasedTraining` in synchronous mode. The seed-averaged gate, the clipping, rounding integers to the nearest value and the 1.25 factor are deliberate departures.

Because members load each other's checkpoints, PBT can only change parameters that keep the shapes of the algorithm state: learning rates and loss coefficients, not `environment.num_envs`, `podracer.config.num_steps`, `replay.capacity` or anything under `network`, `cell`, `torso` or `stack`. The sweeper does not check this. A search over such a key fails in the second generation, when a member's checkpoint no longer fits its fresh state and the restore raises. Searching a budget key does nothing, since the sweeper sets those itself.

Settings live under `hydra.sweeper`:

| Setting | Default | Source |
|---|---|---|
| `members` | 4 | a small population; with `fraction` 0.25 one member copies per generation |
| `seeds` | 4 | enough runs per member for the gate's pooled standard error |
| `generations` | 5 | a few exploit steps per run; must divide `num_steps` and `num_epochs` (10 by default) |
| `fraction` | 0.25 | Ray Tune's `quantile_fraction`; Jaderberg et al. (2017) used 20% |
| `threshold` | 2.0 | about two standard errors, in the spirit of the paper's t-test selection |
| `factors` | [0.8, 1.25] | Jaderberg et al. (2017) use 0.8 and 1.2; 1.25 undoes 0.8 |
| `resample_probability` | 0.25 | Ray Tune's PBT default |
| `seed` | 0 | the sweeper's own random draws |

Seeds follow the job number unless you set `seed`. Setting it gives every run the same seed. The sweep dir gets `population.csv`, with one row per member and generation holding its scores, its parameters and the member it resumed from (`parent`). It also gets `optimization_results.yaml`, which holds the best final member, its checkpoint and its parameter schedule traced back through its parents.
