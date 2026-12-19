from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from boonta import Timestep, Trajectory
from boonta.utils import Key


class Kinetix:
    def __init__(
        self,
        manager,
        render: Callable | None = None,
        batch_size: int | None = None,
    ):
        self.manager = manager
        self.render = render
        self.batch_size = batch_size or manager.batch_size
        self.size = manager.length * self.batch_size
        _, self.length, *_ = self.gather()["action"].shape

    def gather(self) -> dict:
        batch = self.manager.load_next_batch()
        major = np.asarray
        return {
            "action": major(batch.action),
            "action_mask": major(batch.action_mask),
            "done": major(batch.done),
            "env_state": jax.tree.map(major, batch.env_state),
        }

    def weave(self, batch: dict) -> Trajectory:
        env_state = batch["env_state"]
        features = self.render(env_state) if self.render else env_state

        def pad(leaf):
            leaf = jnp.swapaxes(leaf, 0, 1)
            return jnp.concatenate([leaf, leaf[-1:]], axis=0)

        done = jnp.swapaxes(batch["done"], 0, 1)
        length, *rest = done.shape
        action = jnp.swapaxes(batch["action"], 0, 1)
        mask = jnp.swapaxes(batch["action_mask"], 0, 1)
        return Trajectory(
            timesteps=Timestep(
                obs={
                    "entities": jax.tree.map(pad, features),
                    "mask": jnp.concatenate([mask, mask[-1:]], axis=0),
                },
                terminated=jnp.concatenate([jnp.ones_like(done[:1]), done], axis=0),
                truncated=jnp.zeros((length + 1, *rest), bool),
            ),
            actions=action,
            aux={"weight": mask},
        )

    def sample(self, key: Key, num_samples: int) -> Trajectory:
        del key
        count = -(-num_samples // self.batch_size)
        pieces = [self.weave(self.gather()) for _ in range(count)]
        return jax.tree.map(
            lambda *leaves: jnp.concatenate(leaves, axis=1)[:, :num_samples], *pieces
        )

    def close(self) -> None:
        pass

    def levels(self):
        batch = self.manager.validation_batch
        if batch is None:
            return None
        return jax.tree.map(lambda leaf: jnp.asarray(leaf[:, 0]), batch.env_state)


def make(
    dataset_id: str,
    batch_size: int,
    num_polygons: int = 12,
    num_circles: int = 12,
    num_joints: int = 12,
    num_thrusters: int = 12,
    frame_skip: int = 1,
    observation: str = "symbolic_flat",
    shards: int = -1,
    seed: int = 42,
    val_shards: int = 0,
    val_batch_size: int | None = None,
) -> Kinetix:
    from kinetix.data.data_utils import TrajectoryDatasetManager
    from kinetix.environment import StaticEnvParams

    static = StaticEnvParams(
        num_polygons=num_polygons,
        num_circles=num_circles,
        num_joints=num_joints,
        num_thrusters=num_thrusters,
        frame_skip=frame_skip,
    )
    manager = TrajectoryDatasetManager(
        dataset_dir=dataset_id,
        batch_size=batch_size,
        static_env_params=static,
        seed=seed,
        maximum_number_of_shards=shards,
        n_val_shards=val_shards,
        val_batch_size=val_batch_size or batch_size,
        should_expand_static_env_params=False,
    )
    return Kinetix(manager, render=renderer(observation, static), batch_size=batch_size)


def renderer(observation: str, static) -> Callable:
    from kinetix.environment import EnvParams
    from kinetix.environment.spaces import (
        EntityObservations,
        PixelObservations,
        SymbolicObservations,
        SymbolicPaddedObservations,
    )

    kinds = {
        "symbolic_flat": SymbolicObservations,
        "symbolic_entity": EntityObservations,
        "symbolic_flat_padded": SymbolicPaddedObservations,
        "pixels": PixelObservations,
    }
    if observation not in kinds:
        raise ValueError(
            f"Unknown observation type {observation}, expected one of {sorted(kinds)}."
        )
    return jax.vmap(jax.vmap(kinds[observation](EnvParams(), static).get_obs))
