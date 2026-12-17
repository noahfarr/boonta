# datasets

A dataset is a fixed set of recorded transitions that the [`quadinaros`](../podracers/README.md#quadinaros) podracer trains from. It stands where the environment stands in online training. The interface is in [`dataset.py`](dataset.py).

| Method | Runs | Does |
| --- | --- | --- |
| `init()` | once, on the host | returns the dataset state |
| `update(state, key, sharding)` | on the host, once per `train` call | returns the state to sample from next, refreshed when the dataset decides it is due |
| `sample(state, key, num_samples)` | inside the jitted training scan | returns the next state and a batch as a `Trajectory` |
| `close()` | at the end of the run | stops any background work |

The state rides inside the podracer state and is split across devices along the batch. So tag the fields of a state dataclass with `metadata={"partition_spec": P("data")}`. `sample` must be pure JAX, because it runs inside `jax.jit`. `update` runs outside it, just before each `train` call's jitted scan. A dataset that refreshes its data decides when itself, from what its state says it has served, so how training is split into `train` calls does not matter: `FineWeb` and a streamed `Minari` refresh once `sample` has drawn as many items as the pool holds, and return the state unchanged before that.

A batch is a `Trajectory(timesteps, actions, aux)`, the same shape online algorithms see, with time on axis 0 and batch on axis 1. `timesteps` has `T + 1` steps with `terminated[0]` set at episode starts, and `actions` holds the `T` actions taken. `sample` draws `num_samples` of them along the batch axis, and the dataset decides what one is: a dataset exposes `length`, its `T`, the steps in one sample. `Minari`'s is 1, a single transition, and `FineWeb`'s is the window's `length`. Quadinaros counts `num_samples × length` steps per update.

## Minari

[`minari.py`](minari.py) reads a [Minari](https://minari.farama.org) dataset. Minari comes with the `minari` extra, and the module imports it only when a dataset is built. Pick one with the `dataset` config group:

```bash
uv run boonta algorithm=bc environment=brax/mujoco/hopper
```

`bc` and `iql` load `dataset: minari/mujoco/expert` by default, which reads `mujoco/<env_id>/expert-v0`. Its config is [`hangar/config/dataset/minari/mujoco/expert.yaml`](../../hangar/config/dataset/minari/mujoco/expert.yaml):

```yaml
namespace: minari
dataset_id: mujoco/${environment.env_id}/expert-v0
kwargs:
  pool_size: 0
  num_devices: ${mesh.num_devices}
```

`pool_size` decides how much is in memory.

- `0`, or at least the dataset's size, loads every transition once. `update` returns the state unchanged.
- A smaller number streams. The first `update`, and every one after `sample` has drawn as many transitions as the pool holds, returns a new pool of that many transitions, made of whole random episodes with only the last one cut short. A background thread stages the next pool while the current one trains. Pools depend only on the keys `update` receives.

Both trim the rows to a multiple of `num_devices`, so the state splits evenly. `sample` draws single transitions uniformly, so its `length` is 1. `update` replaces the whole state, so a `pit` that writes into a streamed pool loses the write at the next refresh.

## Kinetix

[`kinetix.py`](kinetix.py) reads Kinetix trajectory shards through Kinetix's own `TrajectoryDatasetManager`. Its state is empty. Each `sample` pulls the manager's next batch onto the device through `io_callback` and renders observations from the stored environment states. Batches are whole trajectories of the manager's fixed size, so `num_samples` must equal its `batch_size`, and `length` is the trajectories' number of actions. It is used by the `recurrent_bc` recipe for Kinetix with `dataset=kinetix/offline_m` or `dataset=kinetix/offline_s`, which need `dataset.dataset_id` set to the shard folder.

## Add a dataset

1. Write a class with the four methods. The `Episodes` dummy in [`tests/dummies.py`](../../tests/dummies.py) is a complete in-memory example:

   ```python
   @struct.dataclass(frozen=True)
   class EpisodesState:
       trajectories: Trajectory = struct.field(metadata={"partition_spec": P("data")})


   class Episodes:
       def __init__(self, trajectories: Trajectory):
           self.trajectories = trajectories
           leaf, *_ = jax.tree.leaves(trajectories.actions)
           _, self.length, *_ = leaf.shape

       def init(self) -> EpisodesState:
           return EpisodesState(self.trajectories)

       def update(self, state, key, sharding) -> EpisodesState:
           return state

       def sample(self, state, key, num_samples):
           count, *_ = state.trajectories.actions.shape
           index = jax.random.randint(key, (num_samples,), 0, count)
           return state, jax.tree.map(
               lambda leaf: jnp.swapaxes(leaf[index], 0, 1), state.trajectories
           )

       def close(self) -> None:
           pass
   ```

   A dataset that refreshes its data should place the new state with the `sharding` it is given, as `Minari.stage` does with `jax.device_put`.

2. Register a constructor in `registry` in [`__init__.py`](__init__.py). `datasets.make(namespace, dataset_id, kwargs=...)` calls it as `registry[namespace](dataset_id, **kwargs)`.

3. Add a config file under [`hangar/config/dataset/`](../../hangar/config/dataset) with `namespace`, `dataset_id` and `kwargs`. A recipe takes `dataset` as an input and builds it with `datasets.make(**dataset)` and returns it under the `dataset` key, as [`bc_mujoco.py`](../../hangar/recipes/bc_mujoco.py) does.

4. Test it in [`tests/test_datasets.py`](../../tests/test_datasets.py). Its tests write a small Minari dataset with `publish` from `tests/dummies.py` and run each check on a whole and a streamed source. The podracer side is in [`tests/test_podracers.py`](../../tests/test_podracers.py).
