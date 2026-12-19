# datasets

A dataset is a fixed set of recorded samples that the [`quadinaros`](../podracers/README.md#quadinaros) podracer trains from. It stands where the environment stands in online training, and like an environment for Sebulba it only says how to produce data: Quadinaros owns the buffer on the devices, samples batches from it and decides when to refresh it. The interface is in [`dataset.py`](dataset.py).

| Member | Does |
| --- | --- |
| `length` | the steps in one sample, its `T`: 1 for a single transition |
| `size` | how many samples the dataset holds, or `None` if it has no end |
| `sample(key, num_samples)` | returns `num_samples` samples as a `Trajectory`, on the host |
| `close()` | stops any background work |

A sample is a `Trajectory(timesteps, actions, aux)`, the same shape online algorithms see, with time on axis 0 and samples on axis 1. `timesteps` has `T + 1` steps with `terminated[0]` set at episode starts, and `actions` holds the `T` actions taken. Quadinaros counts `num_samples × length` steps per update.

`sample` runs on the host, outside `jax.jit`, so it may read files and use NumPy. It returns NumPy or JAX arrays, and Quadinaros places them on the devices. Asked for `size` samples or more, it returns every sample of the dataset once. Asked for fewer, it returns a random selection that depends only on the key.

## Minari

[`minari.py`](minari.py) reads a [Minari](https://minari.farama.org) dataset. Minari comes with the `minari` extra, and the module imports it only when a dataset is built. Pick one with the `dataset` config group:

```bash
uv run boonta algorithm=bc environment=brax/mujoco/hopper
```

`bc` and `iql` load `dataset: minari/mujoco/expert` by default, which reads `mujoco/<env_id>/expert-v0`. Its config is [`hangar/config/dataset/minari/mujoco/expert.yaml`](../../hangar/config/dataset/minari/mujoco/expert.yaml):

```yaml
namespace: minari
dataset_id: mujoco/${oc.select:environment.task,${environment.env_id}}/expert-v0
```

A sample is a single transition, so `length` is 1 and `size` is the dataset's number of transitions. Asked for fewer, `sample` returns whole random episodes with only the last one cut short.

## Kinetix

[`kinetix.py`](kinetix.py) reads Kinetix trajectory shards through Kinetix's own `TrajectoryDatasetManager`. A sample is a whole trajectory, so `length` is its number of actions, and `size` is the manager's number of trajectories. `sample` joins the manager's batches until it has `num_samples` trajectories, and renders observations from their stored environment states on the device. The manager shuffles on its own, so the key is unused. The `recurrent_bc` recipe for Kinetix uses it with `dataset=kinetix/offline_m` or `dataset=kinetix/offline_s`, which need `dataset.dataset_id` set to the shard folder, and streams it in buffers of 2048 trajectories:

```bash
uv run boonta train algorithm=recurrent_bc environment=kinetix/kinetix dataset.dataset_id=<shard folder>
```

Its smoke test runs when `BOONTA_KINETIX_DATASET` points at a shard folder.

## FineWeb

[`fineweb.py`](fineweb.py) reads a file of GPT-2 tokens. A sample is a window of `length + 1` consecutive tokens starting at a random position, so `length` steps, and `size` is `None`, since windows can start anywhere. The `recurrent_bc` FineWeb recipe sets Quadinaros's `buffer_size` to 1200 windows.

## Add a dataset

1. Write a class with `length`, `size`, `sample` and `close`. The `Episodes` dummy in [`tests/dummies.py`](../../tests/dummies.py) is a complete in-memory example:

   ```python
   class Episodes:
       def __init__(self, trajectories: Trajectory):
           self.trajectories = trajectories
           leaf, *_ = jax.tree.leaves(trajectories.actions)
           self.size, self.length, *_ = leaf.shape

       def sample(self, key, num_samples):
           index = np.arange(self.size)
           if num_samples < self.size:
               generator = np.random.default_rng(np.asarray(jax.random.key_data(key)))
               index = generator.choice(self.size, num_samples, replace=False)
           return jax.tree.map(
               lambda leaf: np.swapaxes(np.asarray(leaf)[index], 0, 1), self.trajectories
           )

       def close(self) -> None:
           pass
   ```

2. Register a constructor in `registry` in [`__init__.py`](__init__.py). `datasets.make(namespace, dataset_id, kwargs=...)` calls it as `registry[namespace](dataset_id, **kwargs)`.

3. Add a config file under [`hangar/config/dataset/`](../../hangar/config/dataset) with `namespace`, `dataset_id` and `kwargs`. A recipe takes `dataset` as an input and builds it with `datasets.make(**dataset)` and returns it under the `dataset` key, as [`bc_mujoco.py`](../../hangar/recipes/bc_mujoco.py) does.

4. Test it in [`tests/test_datasets.py`](../../tests/test_datasets.py). Its tests write a small Minari dataset with `publish` from `tests/dummies.py` and run each check on the whole dataset and on a smaller sample. The buffer, its refresh and the sampling are tested in [`tests/test_podracers.py`](../../tests/test_podracers.py).
