# hangar

`hangar` turns a Hydra config into a training run. `train.py` asks `recipes.make` for a podracer built by the recipe that serves the chosen algorithm and environment, trains it, and logs the results. `evaluate.py` builds the same podracer, loads a checkpoint into it and evaluates it.

## Run

`hangar` needs Hydra and OmegaConf, which come with the `hangar` extra: `uv sync --extra hangar` installs them, along with what a run uses to monitor itself and show the dashboard. The example below also needs the `gymnax` extra, so install `uv sync --extra hangar --extra gymnax`. Every config group that needs more says which extra in [Install](../README.md#install).

```bash
uv run boonta train algorithm=ppo environment=gymnax/minatar/breakout
```

`boonta train` runs `hangar/train.py` and `boonta evaluate checkpoint=<run or checkpoint directory>` runs `hangar/evaluate.py`; the first reads `config/train.yaml` and the second reads `config/evaluate.yaml`, and both take the same algorithm, environment and curriculum overrides. Evaluation plays `num_steps` greedy steps across all `environment.num_envs` environments, rounded down to whole steps of every environment. By default `num_steps` is `null`, which plays one step past the environment's time limit in each of them, so every environment finishes at least one episode; `environment.num_envs` is the count the recipe trains with, as in PufferLib, so GPU environments are scored over thousands of episodes and host environments run no more than they can train with. Given a run directory, it evaluates every checkpoint the run saved, in step order, with the same keys, and logs each at its step, so a run's `num_artifacts` checkpoints give a greedy learning curve; a checkpoint step directory evaluates only that one. Its artifacts run for every checkpoint, and the `file` logger saves their videos. A single evaluation run then opens the last video with `open_video` from `config/hydra/callbacks/`, through `xdg-open` (`open` on macOS) when there is a display; `hydra/callbacks=[]` turns it off. Without `checkpoint`, it plays the untrained policy that `boonta train` starts from with the same seed and podracer, and a training run with the checkpoint artifact saves that policy at step 0 as well, so every logged point of a learning curve can be evaluated afterwards. Hydra resolves the config relative to the scripts, so they work from any directory, and an installed package gets the same command. A run trains one seed for as many whole updates as fit in `num_steps` (an update is the podracer's `batch_size` steps), and the logged step count is exactly what ran. `train.py` calls the podracer's `train` once per update and logs every update, system monitor included, at the step it ended on, so curves have one point per update. Artifacts such as checkpoints and videos run `num_artifacts` times, every `num_updates // num_artifacts` updates, and after the last update. Each of those stretches also gives one score, the mean of `metric` over its updates, which CARBS and PBT rank runs by. A run can resume from a checkpoint at any update. It writes to `outputs/<date>/<time>-<array id>/`, or to `outputs/<job id>-<array id>/` inside a SLURM job; `boonta evaluate` writes there too, so set `hydra.run.dir=${checkpoint}/evaluation` to keep its videos and metrics beside the checkpoint. A run that saves checkpoints ends by printing the `boonta evaluate` command for it. It keeps the overrides that shape the model and drops what only trains, such as `seed`, `curriculum` and the loggers, so the policy is evaluated on the environment's default levels. A grid multirun also ends with one `boonta evaluate -m` command over all its checkpoints, or one per group of runs whose kept overrides differ.

`boonta profile` runs `hangar/profile.py`, which takes any training config and measures it instead of training it:

```bash
uv run boonta profile algorithm=ppo environment=gymnax/minatar/breakout
```

It builds the run's podracer and measures its three programs: `init`, `train` for one update and `evaluate` for as many steps, so their speeds compare directly. For each it logs `compilation`, the seconds JAX spent compiling it, from JAX's own compile events, and `latency`, the median seconds of `num_trials` calls (10 by default) after a warm-up, with `throughput`, steps per second, for `train` and `evaluate`. The timed calls run the program a training run executes, with nothing added. Then it traces one more call of each with `jax.profiler` and splits its device time between the parts of the run, `algorithm.init`, `algorithm.step`, `algorithm.update`, `environment.init`, `environment.step`, `dataset.sample` and `pit`, plus `memcpy` for memory copies and `podracer` for the podracer's own code, such as assembling the trajectory, logged as seconds beside the timings, such as `train/algorithm.update`. The algorithm's own parts are split out beneath the method that runs them: `network.forward` and `network.backward`, `optimizer.update` and `advantage_estimator`, such as `train/algorithm.update/network.backward`, while `train/algorithm.update` keeps the rest of the update, such as the loss and the minibatching. The parts are wrapped in named scopes, which only add names, and each kernel is traced to its scope through the HLO that XLA dumps to a temporary folder, so the profile times the same program as the timings, with CUDA graphs on, and its parts add up to the call's device time. The traces stay in `trace/` for Perfetto. Everything goes through the loggers, `dashboard` and `file` by default, as metrics at step 0, so `logger=[file,wandb]` or a multirun such as `environment.num_envs=1024,4096` compares configurations.

| Override | Effect |
| --- | --- |
| `seed=3` | Seed of the run: 0 by default, the trial number in a multirun |
| `num_steps=100_000_000` | Environment steps in total |
| `num_artifacts=50` | How many times a run makes its artifacts, such as checkpoints and videos, and scores itself for sweeps, evenly over its updates (10 by default) |
| `checkpoint=<path>` | Start from a run directory (its latest checkpoint) or from a checkpoint step directory, continuing at the checkpoint's step. `checkpoint=<host>:<path>` pulls it over ssh first, with a host from `~/.ssh/config` and rsync or scp, into `~/.cache/boonta/checkpoints` (`BOONTA_CACHE` moves it), and a later call reuses the copy |

### Several machines

`num_processes` above 1 runs one training across that many processes. Set it to the total count, machines times tasks per machine, and launch one task per GPU, for example `srun --nodes=2 --ntasks-per-node=4 uv run boonta train num_processes=8`. `train.py` then calls `jax.distributed.initialize()`, which finds each task's rank and the coordinator through SLURM, Open MPI or JAX's coordinator variables. A count that does not match what the launcher started fails or hangs until it times out. `anakin` and `quadinaros` shard over every device of every task. All tasks write to one directory, `outputs/<job id>-<array id>/`. Process 0 alone runs the file, dashboard, tensorboard and wandb loggers. Every process takes part in an orbax checkpoint save. `sebulba` still runs on one machine.

## Config groups

| Group | Choices | Default |
| --- | --- | --- |
| `algorithm` | the files in `config/algorithm/` | `ppo` |
| `environment` | paths under `config/environment/`, for example `gymnax/minatar/breakout` | `gymnax/minatar/breakout` |
| `podracer` | `anakin` (on-policy), `sebulba` (actor/learner split), `quadinaros` (offline) | picked by the recipe: `anakin`, or `quadinaros` for the offline ones |
| `logger` | `dashboard`, `console`, `file`, `tensorboard`, `wandb`, `trackio`, `orbax`, `huggingface` | `dashboard` |
| `artifact` | `checkpoint`, `video` (plays the first environment greedily at each artifact and draws it as an MP4; needs an environment with `render`), `transcript` | none |
| `torso`, `stack` | recurrent network parts | picked by the recipes that build a stack |
| `environment/auto_reset` | `same_step`, `optimistic` | picked by each JAX environment config; environments that reset themselves have none |
| `buffer` | `transition`, `trajectory`, `episode`, `prioritised_episode` (the last two need `buffer.sample_sequence_length`) | set by the replay algorithms |
| `curriculum` | `default`, and `plr` where a recipe tunes it for the environment | `default` |
| `intrinsic_reward` | `none`, `rnd`, on recipes that take it (PPO on MinAtar) | `none` |
| `dataset` | offline datasets (`minari/mujoco/expert`, `kinetix/offline_m`, `kinetix/offline_s`, `fineweb`); `podracer.buffer_size` below the dataset's size streams it in buffers of that many samples | none |
| `scoring` | `best`, `final`, `mean`: how a run's returns become its score for a sweeper | `best` |
| `recipe` | `<algorithm>/<environment>/<curriculum>`, stored by the recipes in Python | picked from `algorithm`, `environment` and `curriculum` |

The `dashboard` logger's layout follows the terminal dashboard of [PufferLib](https://github.com/PufferAI/PufferLib). It only draws on a terminal: when output is not one, as in a SLURM log, it does nothing, and the `file` or another logger keeps the run's metrics. The `console` logger prints one line at most every `interval` seconds (10 by default), and the last update when the run ends: `Step: 1.00M/5.00M  SPS: 412.0K  Episode Return: 4.500  Episode Length: 812.0`. It shows the step, the steps per second and the metrics named in `keys`, `training/episode_return` and `training/episode_length` by default, and leaves the rest to the other loggers. Each field is padded to the widest value it has shown, so the columns line up. It colours the line with the dashboard's palette on a terminal and prints it plain anywhere else, so `logger=[console,orbax]` gives a SLURM log the run's progress. The `file` logger appends one JSON line per logged update to `metrics.jsonl` in the run directory, `{"step": 4096, "actor/loss": 0.12, ...}`, with `null` for a metric that had no finite value; `pandas.read_json(path, lines=True)` reads it into a table. Loggers and artifacts combine as lists, for example `logger=[file,wandb] artifact=[checkpoint]`. Hydra callbacks are picked the same way from `config/hydra/callbacks/`, beside Hydra's other groups there (`hydra/launcher`, `hydra/sweeper`): training runs `hydra/callbacks=[print_evaluate_command]`, which prints the `boonta evaluate` command after each run and one `boonta evaluate -m` after a grid multirun, each followed by one that evaluates only the latest checkpoints, and `hydra/callbacks=[]` turns it off. The callbacks live in [`callbacks.py`](callbacks.py), beside the resolvers in [`resolvers.py`](resolvers.py), and each config maps the callback's name to its `_target_`, as in the [Hydra docs](https://hydra.cc/docs/experimental/callbacks/). Saving checkpoints to disk takes both the `checkpoint` artifact and the `orbax` logger.

## Recipes

`train.yaml` picks the recipe with `recipe: ${algorithm}/${environment}/${curriculum}`. Each recipe module stores one such config, from Python, for every environment and curriculum it serves, holding its hyperparameters and its knobs. A combination no recipe serves fails while Hydra composes, for example `Could not find 'recipe/dqn/brax/mujoco/ant/default'`, and so does a group the recipe does not take, such as `intrinsic_reward=rnd` with DQN. Knobs of the recipe itself are set under `recipe`, such as `recipe.sticky_action_probability=0.25` for recurrent PPO on MinAtar, and Hydra checks their names and types. `recipes.make(cfg)` calls the recipe and hands what it returns to the podracer. [`recipes/README.md`](recipes/README.md) shows how to write one.

`recipes.load_agent(run)` loads a saved run, from its run directory or a checkpoint directory inside it, as an `Agent`. It rebuilds the podracer from the run's own config, initialises it inside the run's mesh and loads the checkpoint into it, the way resuming a run does. A `TrueSkill` opponent can be a saved run this way, for example `"past": {"_target_": "hangar.recipes.load_agent", "run": "outputs/2026-12-17/14-48-18-0"}` among its `opponents`.

## Sweeps

`hydra/sweeper=carbs` turns a multirun into a CARBS search in which every trial is one run, seeded with its trial number unless you set `seed`. A grid multirun is unaffected:

```bash
uv run boonta train -m hydra/sweeper=carbs algorithm=ippo environment=dune_sea/connectx
uv run boonta train -m algorithm=ippo environment=dune_sea/connectx seed=0,1,2
```

The recipe defines the search space with `search_space=`, a dict from each config key to search to its settings, as in [`recipes/ippo_connectx.py`](recipes/ippo_connectx.py). Each parameter has a `distribution` (`uniform`, `int_uniform`, `uniform_pow2`, `log_normal`, `logit_normal`), a `min` and a `max`, and optionally a `center`, a `scale` and a `rounding_factor`. Without a `center`, CARBS starts in the middle of the range, measured on the parameter's own scale; a `center` outside the range is clamped into it. Without a `scale`, one CARBS unit is a quarter of the range on that scale, so the whole range spans four units, and integer parameters get a scale of at least 3 so that a search step can reach the next integer. A `search_space` entry inside `hyperparameters` narrows the space for the environments under its prefix, merged over the recipe's space: [`recipes/ppo_minatar.py`](recipes/ppo_minatar.py) searches smaller budgets and fewer environments on Gymnasium's MinAtar than on gymnax's. Each `center` interpolates the setting it searches, such as `"${recipe.learning_rate}"`, so a search starts from each environment's own configuration. Every run carries its recipe's space as plain data in the top-level `search_space` key, which the CARBS and PBT sweepers read: their `params` default to `${oc.select:search_space,null}`. Keys set under `hydra.sweeper.params` in a config are merged on top, and `++hydra.sweeper.params={...}` replaces the space.

The sweeper is the `hydra_carbs_sweeper` plugin in `hydra_plugins/` at the repository root. It needs `carbs`, which, with the `submitit` launcher, comes from the `sweep` dependency group; the `slurmpilot` launcher comes from the `slurm` extra (`uv sync --extra hangar --extra slurm`). Its settings live under `hydra.sweeper`: `n_trials` (default 100), `n_jobs` (trials in flight at once, 1), `num_random_samples` (8), `resample_frequency` (5), `max_failure_rate` (1.0), `max_suggestion_cost`, `seed` (0), and `warm_start_from`, an earlier sweep directory or CARBS checkpoint to start from. With `n_jobs` above 1 it keeps that many trials in flight, so each trial needs its own process: trials in one process share Hydra's global config, and with it each other's seeds and output dirs. The sweeper refuses the basic launcher then; on one machine use `hydra/launcher=submitit_local`.

Pick a launcher as usual, for example `hydra/launcher=submitit_local` or `hydra/launcher=submitit/ias` (in `config/hydra/launcher/`). The ConnectX sweep is:

```bash
uv sync --extra hangar --group sweep
uv run boonta train -m hydra/sweeper=carbs algorithm=ippo environment=dune_sea/connectx \
    hydra.sweeper.n_trials=1024 hydra.sweeper.num_random_samples=16 hydra.sweeper.resample_frequency=16 \
    hydra.sweeper.max_failure_rate=0.5 hydra.sweeper.max_suggestion_cost=900 \
    logger=[file,orbax] loggers.orbax.max_to_keep=1 ++loggers.orbax.best=false \
    +artifact=[checkpoint] scoring=final \
    hydra/launcher=submitit_local hydra.launcher.gpus_per_node=1 hydra.launcher.timeout_min=30
```

Results go to `sweeps/<algorithm>/<environment>/<time>/`.

The CARBS sweeper writes `optimization_results.yaml` to the sweep dir: every trial's score, cost and settings, the best single trial, and `best_resampled`, the best configuration it ran more than once, with each of its scores. Finished sweeps are recorded in `hangar/sweeps/` under the same path: copy `multirun.yaml`, `optimization_results.yaml` and the latest `carbs/carbs_experiment/carbs_<N>obs.pt` from the sweep dir.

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
| `budget_variable` | `{num_steps: ${num_steps}}` | each key that sets a run's budget, with its value for the full run |
| `checkpoint` | `checkpoint` | the key that receives the parent's run dir when a member resumes |
| `overrides` | see below | overrides added to every job |

Generation `g` of `G` sets each budget key to its full-run value times `(g + 1) / G`, so `generations` must divide every value. In hangar a generation's run plans `(g + 1) / G` of the steps, and makes its `num_artifacts` artifacts over that plan, the last at its end. A member resuming from its parent's checkpoint continues at the checkpoint's step and runs to the end of its plan. A learning-rate schedule built from `num_steps` is planned anew in every generation, so it restarts or jumps at each one.

Hangar's `overrides` are `scoring=final`, `+artifact@artifacts.checkpoint=checkpoint`, `+logger@loggers.orbax=orbax`, `++loggers.orbax.max_to_keep=1` and `++loggers.orbax.best=false`. So every run scores its last stretch between artifacts and adds the `checkpoint` artifact and an `orbax` logger to whatever artifacts and loggers it already has. The logger writes to its default `${hydra:runtime.output_dir}/checkpoints`, which is the run's own dir, and keeps only the latest checkpoint, from the generation's last update. The next generation passes that run dir as `checkpoint=`, which resolves to `checkpoints/latest`. A command-line override of any key the sweeper sets is dropped from every job, and the budget keys take their full-run values from the command line. The checkpointer saves `algorithm_state` and `step` by default, so a resumed run starts its environments afresh. On `anakin` with JAX environments, `++artifacts.checkpoint.fields=[algorithm_state,environment_state,timestep,step]` also carries the environments, and adding `pit_state` carries a curriculum's own state, such as the league's pool and win rates or PLR's level buffer. Sweep jobs are seeded by job number, so a member's generations still differ in their random keys. A member's fitness is the mean score of its seeds. The worst `fraction` of members, rounded up and at most half, each pick one of as many best members. A loser copies its pick when the gap in mean exceeds `threshold` pooled standard errors. A copier takes the winner's checkpoints seed by seed. It redraws each parameter from the space with probability `resample_probability`. Otherwise it multiplies a continuous or integer parameter by one of `factors` and clips it to `[min, max]`, and it moves a `uniform_pow2` parameter to the neighbouring power of two. Members that copy nothing keep their parameters. A member whose runs all scored nothing copies regardless of the gap. Selection and exploration follow Ray Tune's `PopulationBasedTraining` in synchronous mode. The seed-averaged gate, the clipping, rounding integers to the nearest value and the 1.25 factor are deliberate departures.

Because members load each other's checkpoints, PBT can only change parameters that keep the shapes of the algorithm state: learning rates and loss coefficients, not `environment.num_envs`, `podracer.rollout_length`, `buffer.max_size` or anything under `torso` or `stack`. The sweeper does not check this. A search over such a key fails in the second generation, when a member's checkpoint no longer fits its fresh state and the restore raises. Searching a budget key does nothing, since the sweeper sets those itself.

Settings live under `hydra.sweeper`:

| Setting | Default | Source |
|---|---|---|
| `members` | 4 | a small population; with `fraction` 0.25 one member copies per generation |
| `seeds` | 4 | enough runs per member for the gate's pooled standard error |
| `generations` | 5 | a few exploit steps per run; must divide `num_steps` |
| `fraction` | 0.25 | Ray Tune's `quantile_fraction`; Jaderberg et al. (2017) used 20% |
| `threshold` | 2.0 | about two standard errors, in the spirit of the paper's t-test selection |
| `factors` | [0.8, 1.25] | Jaderberg et al. (2017) use 0.8 and 1.2; 1.25 undoes 0.8 |
| `resample_probability` | 0.25 | Ray Tune's PBT default |
| `seed` | 0 | the sweeper's own random draws |

Seeds follow the job number unless you set `seed`. Setting it gives every run the same seed. The sweep dir gets `population.csv`, with one row per member and generation holding its scores, its parameters and the member it resumed from (`parent`). It also gets `optimization_results.yaml`, which holds the best final member, its checkpoint and its parameter schedule traced back through its parents.
