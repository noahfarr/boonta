import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from jax.experimental.layout import Layout, with_layout_constraint
from jax.sharding import get_abstract_mesh

from boonta.utils.typing import Array, Key, PyTree

from .timestep import Timestep
from .trajectory import Trajectory


@struct.dataclass(frozen=True)
class Weights:
    values: Array
    block_sums: Array
    max_value: Array


@struct.dataclass(frozen=True)
class BufferState:
    timesteps: Timestep
    actions: PyTree
    aux: PyTree
    index: Array
    size: Array
    weights: Weights | None = None


@struct.dataclass(frozen=True)
class Sample:
    trajectory: Trajectory
    indices: Array
    probabilities: Array | None = None


def importance_weights(probabilities: Array, size: int, beta: float = 0.4) -> Array:
    weights = (size * jnp.maximum(probabilities, 1e-10)) ** (-beta)
    return weights / jnp.maximum(weights.max(), 1e-10)


def row_major(tree: PyTree) -> PyTree:
    return jax.tree.map(
        lambda leaf: (
            leaf
            if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
            else with_layout_constraint(leaf, Layout(tuple(range(leaf.ndim))))
        ),
        tree,
    )


def valid_starts(index: Array, size: Array, time: int, sequence_length: int) -> Array:
    positions = jnp.arange(time, dtype=jnp.int32)
    age = (index - 1 - positions) % time
    return (age >= sequence_length - 1) & (age < size)


def block_shape(time: int) -> tuple[int, int]:
    block_size = max(1, math.isqrt(time))
    num_blocks = math.ceil(time / block_size)
    return num_blocks, block_size


def sum_blocks(weights: Array) -> Array:
    (time,) = weights.shape
    num_blocks, block_size = block_shape(time)
    pad = num_blocks * block_size - time
    if pad > 0:
        weights = jnp.pad(weights, (0, pad))
    return weights.reshape(num_blocks, block_size).sum(axis=-1)


def sample_categorical(weights: Array, uniform: Array) -> Array:
    cdf = jnp.cumsum(weights, axis=-1)
    total = cdf[..., -1:]
    target = jnp.minimum(uniform[..., None] * total, jnp.nextafter(total, 0.0))
    return jnp.sum(cdf <= target, axis=-1).astype(jnp.int32)


def sample_two_level(
    values: Array,
    sums: Array,
    valid: Array,
    has_mass: Array,
    fallback_row: Array,
    fallback_sums: Array,
    key: Key,
    count: int,
) -> tuple[Array, Array, Array]:
    rows, time = values.shape
    _, block_size = block_shape(time)
    active_sums = jnp.where(has_mass, sums, jnp.broadcast_to(fallback_sums, sums.shape))
    row_sums = active_sums.sum(axis=-1)
    total = row_sums.sum()

    row_key, block_key, slot_key = jax.random.split(key, 3)
    stratified = (
        jnp.arange(count, dtype=jnp.float32) + jax.random.uniform(row_key, (count,))
    ) / count
    if rows > 1:
        row_uniform = stratified
        block_uniform = jax.random.uniform(block_key, (count,))
    else:
        row_uniform = jax.random.uniform(row_key, (count,))
        block_uniform = stratified
    slot_uniform = jax.random.uniform(slot_key, (count,))

    row_cdf = jnp.cumsum(row_sums)
    row_target = jnp.minimum(row_uniform * total, jnp.nextafter(total, 0.0))
    sampled_rows = jnp.minimum(
        jnp.searchsorted(row_cdf, row_target, side="right").astype(jnp.int32),
        rows - 1,
    )
    sampled_blocks = sample_categorical(active_sums[sampled_rows], block_uniform)

    positions = (
        sampled_blocks[:, None] * block_size
        + jnp.arange(block_size, dtype=jnp.int32)[None, :]
    )
    in_bounds = positions < time
    clamped = jnp.minimum(positions, time - 1)
    raw_weights = jnp.where(
        has_mass,
        jnp.where(valid[clamped], values[sampled_rows[:, None], clamped], 0.0),
        fallback_row[clamped],
    )
    block_weights = jnp.where(in_bounds, raw_weights, 0.0)
    slot_offsets = sample_categorical(block_weights, slot_uniform)
    sampled_positions = sampled_blocks * block_size + slot_offsets
    sampled_weights = block_weights[jnp.arange(count, dtype=jnp.int32), slot_offsets]
    return sampled_rows, sampled_positions, sampled_weights / total


def gather_trajectory(
    timesteps: Timestep,
    actions: PyTree,
    aux: PyTree,
    rows: Array,
    starts: Array,
    sequence_length: int,
) -> Trajectory:
    leaf, *_ = jax.tree.leaves(timesteps)
    _, time, *_ = leaf.shape
    if sequence_length == 1:
        next_starts = (starts + 1) % time
        return Trajectory(
            timesteps=jax.tree.map(
                lambda leaf: jnp.stack(
                    [leaf[rows, starts], leaf[rows, next_starts]], axis=0
                ),
                timesteps,
            ),
            actions=jax.tree.map(lambda leaf: leaf[rows, starts][None], actions),
            aux=jax.tree.map(lambda leaf: leaf[rows, starts][None], aux),
        )
    step_positions = (
        starts[None, :] + jnp.arange(sequence_length, dtype=jnp.int32)[:, None]
    ) % time
    timestep_positions = (
        starts[None, :] + jnp.arange(sequence_length + 1, dtype=jnp.int32)[:, None]
    ) % time
    row_grid = rows[None, :]
    return Trajectory(
        timesteps=jax.tree.map(
            lambda leaf: leaf[row_grid, timestep_positions], timesteps
        ),
        actions=jax.tree.map(lambda leaf: leaf[row_grid, step_positions], actions),
        aux=jax.tree.map(lambda leaf: leaf[row_grid, step_positions], aux),
    )


def write_steps(
    stored: PyTree, added: PyTree, index: Array, length: int, time: int
) -> PyTree:
    if length == 1:
        return row_major(
            jax.tree.map(
                lambda target, source: target.at[:, index].set(source[0]),
                stored,
                added,
            )
        )
    positions = (index + jnp.arange(length, dtype=jnp.int32)) % time
    return row_major(
        jax.tree.map(
            lambda target, source: target.at[:, positions].set(
                jnp.swapaxes(source, 0, 1)
            ),
            stored,
            added,
        )
    )


@dataclass
class Buffer:
    max_size: int
    batch_size: int
    sequence_length: int = 1
    min_size: int | None = None
    weight_exponent: float | None = None

    def __post_init__(self):
        assert self.max_size >= 2, (
            f"Expected max_size to be at least 2, got {self.max_size}."
        )
        assert self.batch_size >= 1, (
            f"Expected batch_size to be at least 1, got {self.batch_size}."
        )
        assert self.sequence_length >= 1, (
            f"Expected sequence_length to be at least 1, got {self.sequence_length}."
        )
        if self.min_size is not None:
            assert self.min_size >= 1, (
                f"Expected min_size to be at least 1, got {self.min_size}."
            )
        if self.weight_exponent is not None:
            assert self.weight_exponent >= 0.0, (
                f"Expected weight_exponent to be at least 0, got "
                f"{self.weight_exponent}."
            )

    @property
    def weighted(self) -> bool:
        return self.weight_exponent is not None

    def init(
        self, timestep: Timestep, action: PyTree, aux: PyTree = None
    ) -> BufferState:
        leaf, *_ = jax.tree.leaves(timestep)
        rows, *_ = leaf.shape
        time = self.max_size // rows
        assert time >= self.sequence_length + 1, (
            f"Each row needs at least {self.sequence_length + 1} slots for "
            f"sequence_length={self.sequence_length}, but max_size // rows is "
            f"{self.max_size} // {rows} = {time}."
        )
        if self.min_size is not None:
            capacity = rows * (time - 1)
            assert self.min_size <= capacity, (
                f"Expected min_size ({self.min_size}) to fit in capacity "
                f"({rows} * {time - 1} = {capacity})."
            )
        aux = {} if aux is None else aux

        def allocate(template: Array) -> Array:
            _, *rest = template.shape
            return jnp.zeros((rows, time, *rest), dtype=template.dtype)

        weights = None
        if self.weighted:
            num_blocks, _ = block_shape(time)
            weights = Weights(
                values=row_major(jnp.zeros((rows, time), dtype=jnp.float32)),
                block_sums=row_major(jnp.zeros((rows, num_blocks), dtype=jnp.float32)),
                max_value=jnp.array(1.0, dtype=jnp.float32),
            )

        return BufferState(
            timesteps=row_major(jax.tree.map(allocate, timestep)),
            actions=row_major(jax.tree.map(allocate, action)),
            aux=row_major(jax.tree.map(allocate, aux)),
            index=jnp.array(0, dtype=jnp.int32),
            size=jnp.array(0, dtype=jnp.int32),
            weights=weights,
        )

    def add(self, state: BufferState, trajectory: Trajectory) -> BufferState:
        stored_leaf, *_ = jax.tree.leaves(state.timesteps)
        rows, time, *_ = stored_leaf.shape
        added_leaf, *_ = jax.tree.leaves(trajectory.timesteps)
        num_timesteps, added_rows, *_ = added_leaf.shape
        length = num_timesteps - 1
        assert added_rows == rows, (
            f"Expected trajectory with {rows} rows, got {added_rows}."
        )
        assert 1 <= length < time, (
            f"Cannot add {length} steps at once to rows holding {time} slots."
        )

        index = state.index
        next_index = (index + length) % time
        next_size = jnp.minimum(state.size + length, time - 1)

        if length == 1:
            timesteps = row_major(
                jax.tree.map(
                    lambda target, source: (
                        target.at[:, index]
                        .set(source[0])
                        .at[:, next_index]
                        .set(source[1])
                    ),
                    state.timesteps,
                    trajectory.timesteps,
                )
            )
        else:
            timesteps = write_steps(
                state.timesteps, trajectory.timesteps, index, length + 1, time
            )
        actions = write_steps(state.actions, trajectory.actions, index, length, time)
        aux = write_steps(state.aux, trajectory.aux, index, length, time)

        state = state.replace(
            timesteps=timesteps,
            actions=actions,
            aux=aux,
            index=next_index,
            size=next_size,
        )
        if not self.weighted:
            return state

        assert state.weights is not None
        if length == 1:
            values = state.weights.values.at[:, index].set(state.weights.max_value)
        else:
            step_positions = (index + jnp.arange(length, dtype=jnp.int32)) % time
            values = state.weights.values.at[:, step_positions].set(
                state.weights.max_value
            )

        valid = valid_starts(next_index, next_size, time, self.sequence_length)
        num_blocks, block_size = block_shape(time)
        num_touched = min(
            num_blocks, math.ceil((length + self.sequence_length) / block_size) + 2
        )
        start_block = ((index - (self.sequence_length - 1)) % time) // block_size
        touched = (start_block + jnp.arange(num_touched, dtype=jnp.int32)) % num_blocks
        block_positions = (
            touched[:, None] * block_size
            + jnp.arange(block_size, dtype=jnp.int32)[None, :]
        )
        clamped = jnp.minimum(block_positions, time - 1)
        mask = (block_positions < time) & valid[clamped]
        touched_sums = jnp.where(mask[None, :, :], values[:, clamped], 0.0).sum(axis=-1)
        sums = state.weights.block_sums.at[:, touched].set(touched_sums)
        return state.replace(
            weights=state.weights.replace(
                values=row_major(values),
                block_sums=row_major(sums),
            ),
        )

    def can_sample(self, state: BufferState) -> Array:
        leaf, *_ = jax.tree.leaves(state.timesteps)
        rows, time, *_ = leaf.shape
        min_size = (
            min(self.batch_size, rows * (time - 1))
            if self.min_size is None
            else self.min_size
        )
        return (state.size * rows >= min_size) & (state.size >= self.sequence_length)

    def set_weights(
        self, state: BufferState, indices: Array, weights: Array
    ) -> BufferState:
        assert self.weighted, (
            "set_weights requires a weighted buffer (set weight_exponent)."
        )
        assert state.weights is not None
        rows, time = state.weights.values.shape
        num_blocks, block_size = block_shape(time)
        flat_indices = indices.reshape(-1).astype(jnp.int32)
        scaled = (
            jnp.maximum(weights.reshape(-1), 0.0).astype(jnp.float32)
            ** self.weight_exponent
        )
        valid = valid_starts(state.index, state.size, time, self.sequence_length)

        active_mesh = get_abstract_mesh()
        shards = active_mesh.shape.get("data", 1) if active_mesh.size else 1
        if rows % shards != 0:
            shards = 1
        rows_per_shard = rows // shards

        def update_shard(shard_values, shard_sums, shard_id):
            low = shard_id * rows_per_shard
            row_indices = flat_indices // time
            positions = flat_indices % time
            block_indices = positions // block_size
            in_shard = (row_indices >= low) & (row_indices < low + rows_per_shard)
            local_rows = jnp.where(in_shard, row_indices - low, rows_per_shard)
            shard_values = shard_values.at[local_rows, positions].set(
                scaled, mode="drop"
            )
            safe_rows = jnp.where(in_shard, row_indices - low, 0)
            block_positions = (
                block_indices[:, None] * block_size
                + jnp.arange(block_size, dtype=jnp.int32)[None, :]
            )
            clamped = jnp.minimum(block_positions, time - 1)
            in_bounds = (block_positions < time) & valid[clamped]
            block_weights = jnp.where(
                in_bounds, shard_values[safe_rows[:, None], clamped], 0.0
            )
            shard_sums = shard_sums.at[local_rows, block_indices].set(
                block_weights.sum(axis=-1), mode="drop"
            )
            return shard_values, shard_sums

        if shards == 1:
            values, sums = update_shard(
                state.weights.values, state.weights.block_sums, jnp.int32(0)
            )
        else:
            grouped_values = state.weights.values.reshape(shards, rows_per_shard, time)
            grouped_sums = state.weights.block_sums.reshape(
                shards, rows_per_shard, num_blocks
            )
            values, sums = jax.vmap(update_shard)(
                grouped_values, grouped_sums, jnp.arange(shards, dtype=jnp.int32)
            )
            values = values.reshape(rows, time)
            sums = sums.reshape(rows, num_blocks)

        return state.replace(
            weights=Weights(
                values=row_major(values),
                block_sums=row_major(sums),
                max_value=jnp.maximum(state.weights.max_value, jnp.max(scaled)),
            ),
        )

    @staticmethod
    def clear(state: BufferState, mask: Array | None = None) -> BufferState:
        if mask is None:
            mask = jnp.ones_like(state.index, dtype=bool)
        weights = None
        if state.weights is not None:
            row_mask = mask.reshape(
                (*mask.shape, *(1,) * (state.weights.values.ndim - mask.ndim))
            )
            weights = Weights(
                values=row_major(
                    jnp.where(
                        row_mask,
                        jnp.zeros_like(state.weights.values),
                        state.weights.values,
                    )
                ),
                block_sums=row_major(
                    jnp.where(
                        row_mask,
                        jnp.zeros_like(state.weights.block_sums),
                        state.weights.block_sums,
                    )
                ),
                max_value=jnp.where(
                    mask,
                    jnp.ones_like(state.weights.max_value),
                    state.weights.max_value,
                ),
            )
        return state.replace(
            index=jnp.where(mask, jnp.zeros_like(state.index), state.index),
            size=jnp.where(mask, jnp.zeros_like(state.size), state.size),
            weights=weights,
        )

    def sample(self, state: BufferState, key: Key) -> Sample:
        leaf, *_ = jax.tree.leaves(state.timesteps)
        rows, time, *_ = leaf.shape
        blocks = math.gcd(self.batch_size, rows)
        rows_per_block = rows // blocks
        per_block = self.batch_size // blocks

        def split_blocks(leaf: Array) -> Array:
            _, *rest = leaf.shape
            return leaf.reshape(blocks, rows_per_block, *rest)

        def merge_blocks(leaf: Array) -> Array:
            length, _, _, *rest = leaf.shape
            return leaf.reshape(length, self.batch_size, *rest)

        timesteps, actions, aux = jax.tree.map(
            split_blocks, (state.timesteps, state.actions, state.aux)
        )

        if not self.weighted:
            num_valid = jnp.maximum(state.size - self.sequence_length + 1, 1)

            def sample_uniform(
                block_timesteps, block_actions, block_aux, block_id, block_key
            ):
                row_key, position_key = jax.random.split(block_key)
                local_rows = jax.random.randint(
                    row_key, (per_block,), 0, rows_per_block, dtype=jnp.int32
                )
                offsets = jax.random.randint(
                    position_key, (per_block,), 0, num_valid, dtype=jnp.int32
                )
                positions = (state.index - self.sequence_length - offsets) % time
                trajectory = gather_trajectory(
                    block_timesteps,
                    block_actions,
                    block_aux,
                    local_rows,
                    positions,
                    self.sequence_length,
                )
                global_rows = block_id * rows_per_block + local_rows
                return trajectory, global_rows * time + positions

            trajectories, indices = jax.vmap(sample_uniform, out_axes=(1, 0))(
                timesteps,
                actions,
                aux,
                jnp.arange(blocks, dtype=jnp.int32),
                jax.random.split(key, blocks),
            )
            return Sample(
                trajectory=jax.tree.map(merge_blocks, trajectories),
                indices=indices.reshape(self.batch_size),
            )

        assert state.weights is not None
        valid = valid_starts(state.index, state.size, time, self.sequence_length)
        fallback_row = jnp.where(
            valid.any(), valid, jnp.arange(time, dtype=jnp.int32) == 0
        ).astype(jnp.float32)
        fallback_sums = sum_blocks(fallback_row)
        values = split_blocks(state.weights.values)
        sums = split_blocks(state.weights.block_sums)

        def sample_weighted(
            block_timesteps,
            block_actions,
            block_aux,
            block_values,
            block_sums,
            block_id,
            block_key,
        ):
            has_mass = block_sums.sum() > 0.0
            local_rows, positions, probabilities = sample_two_level(
                block_values,
                block_sums,
                valid,
                has_mass,
                fallback_row,
                fallback_sums,
                block_key,
                per_block,
            )
            trajectory = gather_trajectory(
                block_timesteps,
                block_actions,
                block_aux,
                local_rows,
                positions,
                self.sequence_length,
            )
            global_rows = block_id * rows_per_block + local_rows
            return trajectory, global_rows * time + positions, probabilities / blocks

        trajectories, indices, probabilities = jax.vmap(
            sample_weighted, out_axes=(1, 0, 0)
        )(
            timesteps,
            actions,
            aux,
            values,
            sums,
            jnp.arange(blocks, dtype=jnp.int32),
            jax.random.split(key, blocks),
        )
        return Sample(
            trajectory=jax.tree.map(merge_blocks, trajectories),
            indices=indices.reshape(self.batch_size),
            probabilities=probabilities.reshape(self.batch_size),
        )
