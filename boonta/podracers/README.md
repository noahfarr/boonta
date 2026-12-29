# podracers

A podracer is the training loop. It owns the devices and the sharding, calls the [algorithm](../algorithms/README.md) and the [environment](../environments/README.md), and nothing else. All three share one interface, from [`podracer.py`](podracer.py).

| Method | Does |
| --- | --- |
| `init(key)` | builds the environment and algorithm states |
| `train(state, key, num_steps)` | runs as many whole updates as fit in `num_steps` steps |
| `evaluate(state, key, num_steps)` | restarts the environment and plays `num_steps` greedy steps across all environments |
| `close(state)` | frees the environment |
| `batch_size` | the steps one update consumes |

None of these methods return metrics. Components log with `lox.log`, and each podracer wraps `train` and `evaluate` with `lox.spool`, so both give back `(state, logs)`.

Each compiled method is an ordinary `jax.jit`, with the podracer as a static argument (`@partial(jax.jit, static_argnums=0)`, which is why podracers are `@dataclass(eq=False)`), and `train` and `evaluate` stack `lox.spool` and `lox.strip` under it. Every output takes its layout from the `auto_axes` region its method ends with. On `anakin` that covers `init`, `train`, `evaluate` and `close`. `quadinaros` jits `update` and `evaluate`, its `init` compiles `init_fn` with its buffer as an input split over `data`, and its `train` refreshes the buffer on the host when it is due, before calling `update`. `sebulba` jits `unroll` and `update`, which its actor threads and its learner call. Its `init` and `evaluate` first place one actor on its device and then jit `actor_init_fn` and `evaluate_fn` there, so `evaluate` compiles again on every call. `rollout` stays a plain method on every podracer, for an artifact that drives the loop itself, and `type(podracer).train.lower(podracer, ...)` shows a compiled program.

## Which one to use

| Podracer | In plain words | Pick it when |
| --- | --- | --- |
| [`anakin`](anakin.py) | acting, stepping and learning compile into one program, split across every device | the environment is written in JAX |
| [`sebulba`](sebulba.py) | actor threads collect rollouts while a learner trains, and they swap parameters through queues | the environment is slow or not JAX, such as Gymnasium |
| [`quadinaros`](quadinaros.py) | trains on batches from a fixed dataset and only plays the environment to evaluate | offline RL and behaviour cloning |

Pick one with `podracer=sebulba` on the command line. Offline algorithms such as `bc` choose `quadinaros` in their own config.

## Steps and updates

`batch_size` is the number of steps one update trains on.

- `anakin`: `num_envs × rollout_length × num_agents`.
- `sebulba`: the same, times the number of actor devices.
- `quadinaros`: `num_updates × num_samples × length`, where `length` is the dataset's steps per sample, because each of its updates runs `num_updates` updates of the algorithm, each on a fresh batch of `num_samples` samples.

`train` rounds `num_steps` down to whole updates, `num_steps // batch_size` of them, and raises a `ValueError` if not even one fits. `evaluate` rounds `num_steps` down to whole steps of every environment, `num_steps // (num_envs × num_agents)` of them, with the same error. Either way `state.step` counts the steps that actually ran. `hangar/train.py` splits `num_steps` into `num_epochs` epochs of the same whole number of updates and passes each epoch's exact step count, so a run's epochs never round.

The podracer counts steps into `state.step`. The online podracers add `num_envs × num_agents` after every environment step. `quadinaros` adds `num_samples × length` after every update of the algorithm.

## Sharding

The run owns the mesh. `boonta.utils.mesh(num_devices, offset, model=1, backend=None)` builds one with explicit axes `("data", "model")`: `model` takes `model` devices for tensor parallelism and `data` takes the rest. `backend` is the one `jax.devices` takes, `cpu`, `gpu` or `tpu`, and `None` is JAX's default. `train.py` and `evaluate.py` build it from the top-level `mesh:` config, over every device by default (`mesh.model=2` reshapes it), and call `jax.set_mesh` after `recipes.make`. Components are built before the mesh is set, because an array created under an explicit mesh carries that mesh in its type into every region that later touches it.

Every array's layout is part of its type, and it is declared in two places:

- **Weights** are labelled by the network that owns them with Flax's `nn.with_partitioning(init, names)`, naming mesh axes. Qwen3 labels each kernel with both axes, such as `("data", "model")` for a column-parallel kernel and `("model", "data")` for the row-parallel one after it, so `data` is FSDP and `model` is tensor parallelism. `LoRA` carries its block's labels onto the frozen pretrained weights, quantized or not, and a recipe labels the embedding it builds. An unlabelled weight is replicated. Optimizer moments are built from the labelled parameters, so they take the same labels.
- **Everything else** is a dataclass field tagged `struct.field(metadata={"partition_spec": P("data")})` when it holds one row per environment, or `P()` to keep it whole. A field without a tag inherits its parent's, and a scalar is always replicated. On `anakin` and `quadinaros` the timesteps, environment states and recurrent carry are split over `data` this way, as are the replay buffers an algorithm tags. The attention KV cache splits over `data` like the rest of the carry. An architecture that splits its attention over `model` passes `SelfAttention(carry_type=TensorParallelSelfAttentionCarry)`, as Qwen3 does, whose keys and values are tagged `P("data", None, "model", None)` and so also split heads over `model`. On `sebulba` each actor keeps its environments whole on its own device, and only the learner's state is sharded.

`boonta.utils.get_partition_spec(tree)` reads both, like Flax's `nn.get_partition_spec` extended to the tags. Every podracer then follows one pattern:

- `init` nests its body as `init_fn`, traces it with `jax.eval_shape` to read the layout, and runs it in a `jax.sharding.auto_axes` region with that layout, so each device builds only its own share. Two labelled 4096×4096 layers with Adam on a 2×2 mesh take 48 MiB per device this way instead of 192 MiB. The trace runs in an auto region too, because Flax's labels constrain the weights they create, and under explicit axes a constraint is an assertion.
- `train` and `evaluate` run each update in an `auto_axes` region that returns the state in the layout its types carry, read once with `jax.typeof(leaf).sharding.spec`. Environments, algorithms and networks run in auto mode and know nothing about devices, and a scan's state cannot drift into a layout XLA chose.
- `quadinaros` places its buffer split over `data` along the samples, and each device samples its batch from its own part inside `jax.shard_map`, so no device ever holds all of the buffer and only gradients cross devices. The batches therefore depend on how many devices the `data` axis has.
- `sebulba`'s actor threads run without a mesh, because `jax.set_mesh` holds per thread, so their arrays are placed with `make_single_device_sharding`.

A label that cannot split a dimension evenly fails in `init` with JAX's own error.

## pit

All three podracers take a hook, `pit`. It defaults to doing nothing, and `None` means the same as `Pit()`.

A `pit` is a [`Pit`](podracer.py) with three methods, like an algorithm that acts on the environment instead of the agent:

- `init(key, state)` returns the pit's own state, built from the podracer's starting state. The podracer keeps it in `state.pit_state`, replicated. The default returns `None`.
- `update(pit_state, key, trajectory, algorithm_state)` learns from the rollout and returns the new pit state. It fires after every `algorithm.update`, with the trajectory that update trained on and the updated algorithm state. It never touches the environment. On `quadinaros` the trajectory is the sampled batch.
- `pit(key, state)` acts: it reads `state.pit_state` and rewrites the environment, such as a curriculum choosing the next level or a league seating an opponent. It fires once per update, at `init`, after every `update`, and after `evaluate` restarts the environment. It never sees trajectories. It may also rewrite `state.algorithm_state`, as the league does to restart a learner it just admitted. Since `evaluate` fires it again without an update in between, the call must give the same result when repeated.

The pit state is replicated unless its own dataclass fields carry a tag, so a pit that keeps one value per environment tags that field `metadata={"partition_spec": P("data")}`.

The pit must fire in all those places. `evaluate` restarts the environment at its default settings, so a `pit` skipped there would evaluate a game training never played. A recipe passes the hook by returning `pit` in its dict. A [curriculum](../curricula/curriculum.py) supplies it: it takes `(algorithm, environment, **kwargs)` and returns `(algorithm, environment, pit)`. [`tests/test_podracers.py`](../../tests/test_podracers.py) counts the calls on every podracer.

## anakin

`init`, `train` and `evaluate` are each one `jax.jit` call. `train` scans over updates, and each update scans `rollout_length` environment steps and then calls `algorithm.update`. The environments are split across the mesh, and parameters are replicated unless the network labels them.

## sebulba

Each actor device owns its own environments and steps them in its own thread. `num_envs` is per actor, so an update trains on `actors × num_envs` environments. Actors and learner form a Kahn process network: they communicate only through first-in-first-out queues, read with blocking `get`, so the result does not depend on thread timing. Each actor has a parameter queue from the learner and a rollout queue to it. The actor threads start on the first `train` and run until `close`: an actor takes parameters, plays one rollout with them and puts it in its rollout queue, while the learner takes one rollout from every actor per update, in actor order, joins them along the environment axis, updates, and puts the new parameters in every parameter queue. Every update gets the next version number, which never repeats over the podracer's life, and the state `train` returns carries the last one as `version`. The pipeline continues while `train` gets a state with the pipeline's own version, which only the state it last returned has. Any other state, such as one loaded from a checkpoint or an older one, stops the actors and starts them again from that state, so training twice from one state gives the same result. An actor's error is put in its rollout queue and raised by `train`, which then stops every actor. Evaluation and artifacts open their own environments with `init`, so nothing they do touches the actors'.

`policy_lag` sets how many updates the parameters an actor plays with trail the learner's, and defaults to 1. Each parameter queue starts with `policy_lag + 1` copies of the first parameters, the initial tokens of the loop between learner and actor. Every rollout uses one set of parameters and every update returns one, so the loop always holds `policy_lag + 1` of them, which bounds both queues without a maximum size and keeps the actors at most `policy_lag + 1` rollouts ahead. So update *k* trains on a rollout played with the parameters of update *k*−`policy_lag` (the first ones while *k* < `policy_lag`), however the updates are split into `train` calls, and between calls the actors keep playing until they run out of parameters, so acting overlaps everything else. `policy_lag=0` is synchronous: actors wait for every update. Each rollout's key comes from its actor and its number, so a run is reproducible at a fixed seed. Every update logs the lag it trained with as `sebulba/policy_lag`. Set it with `podracer.policy_lag=0` on the command line.

The state is `SebulbaState(actors, algorithm_state, step, pit_state, version)`. Its `actors` are the actors as of the last rollout the learner trained on; the running actors may be up to `policy_lag` rollouts further on. `algorithm_state` and `pit_state` exist once, as the learner's. Actors receive `algorithm_state` without the fields tagged to split over `data`, such as replay buffers: those hold one row per learner environment, which no actor plays, so an algorithm's `step` must not read them. Between rollouts each `ActorState` holds only the actor's timestep, environment state, recurrent carry; while it plays it also holds the parameters, `pit_state` and step it received. Each actor hands the learner the carry it started and ended each rollout on, so every actor keeps its own lap state across rollouts. `pit.update` runs on the learner after every update, and the learner sends the new `pit_state` to the actors along with `algorithm_state`, with the same lag. The `pit` call runs on the actor, and what they write into `algorithm_state` or `pit_state` is dropped after the rollout, except the step count. `evaluate` runs on the first actor. `sebulba` rejects `Population`, and so the league.

Actors and the learner run on separate devices, so acting never waits for a backward pass. The learner runs on the run's mesh, and each actor's environments are split across the learner's devices, so `num_envs` must divide by their number; `init` checks this. The actors take every device the run's mesh leaves free. By default the run's mesh is the last three quarters of the devices, so a quarter act and the rest learn, the 1:3 split the [Podracer paper](https://arxiv.org/abs/2104.06272) suggests for model-free agents: 2 GPUs give 1 actor and 1 learner device, 4 give 1 and 3, and 8 give 2 and 6. On one device both share it. To choose the split yourself, set the run's mesh:

```bash
uv run boonta podracer=sebulba mesh.offset=2 mesh.num_devices=2
```

`actor_mesh` names the actors' devices instead, on any backend. It runs one actor per device, so this plays on the CPU while the learner keeps every device of the run's mesh:

```bash
JAX_NUM_CPU_DEVICES=4 uv run boonta podracer=sebulba "podracer.actor_mesh={_target_:boonta.utils.mesh,num_devices:4,backend:cpu}"
```

JAX counts all CPU cores as one device unless `JAX_NUM_CPU_DEVICES` splits them, and it hides the CPU when `JAX_PLATFORMS` is set without `cpu`. Acting on the CPU suits small networks, and a large one leaves the learner waiting. Networks with `SelfAttention` cannot act there when the machine has a GPU that runs cuDNN attention, because the choice follows the machine and not the actor; they fail to compile. On one GPU shared by both, JAX runs a rollout and an update one after the other, so a `policy_lag` above 0 gains no speed there. `evaluate` always plays on the run's mesh.

## quadinaros

`quadinaros` trains from a [dataset](../datasets/README.md). It keeps a buffer of samples on the devices in `state.buffer`, a `Trajectory` with samples on axis 1, and `update` is a jitted scan in which every update of the algorithm draws `num_samples` of them uniformly from the buffer. `buffer_size` is how many samples the buffer holds. Left at `None`, or at least the dataset's `size`, the whole dataset is loaded once at `init`. A smaller buffer streams: a buffer lasts `buffer_size × length` steps, and when a `train` call would carry `state.step` past the next multiple of that, `train` asks the dataset for a fresh buffer before its `update`. The decision depends only on `state.step`, so it does not matter how training is split into `train` calls, and a resumed run refreshes where it left off. A dataset with no end, such as FineWeb, needs a `buffer_size`. Quadinaros asks for a multiple of the `data` axis's device count, rounding down, so the buffer splits evenly. One call trains `num_updates` updates (default 1). An offline update is small, often a single MLP step on 256 rows, so one per call leaves the GPU idle while the host dispatches the call and logs it. BC on HalfCheetah trains at 111k steps/s with one update per call and at 3.6M with 64, which its recipe uses. This is JAX-CORL's `n_jitted_updates` and Keras's `steps_per_execution`. A `pit` that rewrites `state.buffer` changes what the next updates sample, until the buffer is refreshed. `close` also closes the dataset.

## Several machines

Set `num_processes` to the total number of processes and start one per GPU, for example with `srun --nodes=2 --ntasks-per-node=4 uv run boonta num_processes=8`. `train.py` then calls `jax.distributed.initialize`, and the run's mesh spans every device of every process. `sebulba` runs on one machine. See [`hangar/README.md`](../../hangar/README.md).

## Add a podracer

A new podracer is a `@dataclass(eq=False)` taking `(config, algorithm, environment, ..., pit)` that implements the methods above, jits the ones that compile with the podracer as a static argument, and lays out its state as the others do: `init` through `get_partition_spec` and `auto_axes`, and each update through `auto_axes` with the layout the state's types carry. It gets a config file in `hangar/config/podracer/` whose `_target_` is the class.
