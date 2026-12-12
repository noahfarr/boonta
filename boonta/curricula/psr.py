from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct

from boonta.algorithms import Algorithm
from boonta.algorithms.advantage_estimators import generalized_advantage_estimator
from boonta.environments.wrappers import ArchiveAutoReset, ArchiveAutoResetState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition


@struct.dataclass
class Ledger:
    lengths: Array
    lengths_cursor: Array
    scores: Array
    scored: Array
    restored_from: Array
    archive_cursor: Array


def even(present: Array) -> Array:
    return present / jnp.maximum(present.sum(), 1)


def proportional(worth: Array, committed: Array, budget: float, present: Array) -> Array:
    weights = jnp.where(present, worth, 0.0)
    total = weights.sum()
    return jnp.where(total > 0, weights / jnp.where(total > 0, total, 1.0), even(present))


def water_filling(worth: Array, committed: Array, budget: float, present: Array) -> Array:
    root = jnp.sqrt(jnp.where(present, worth, 0.0))
    committed = jnp.where(present, committed, 0.0)

    def restarts(level):
        return jnp.maximum(level * root - committed, 0.0)

    def halve(_, bounds):
        low, high = bounds
        middle = (low + high) / 2
        short = restarts(middle).sum() < budget
        return jnp.where(short, middle, low), jnp.where(short, high, middle)

    ceiling = (budget + committed.sum()) / jnp.maximum(root.sum(), 1e-30)
    _, level = jax.lax.fori_loop(0, 64, halve, (0.0, ceiling))
    filling = restarts(level)
    total = filling.sum()
    return jnp.where(total > 0, filling / jnp.where(total > 0, total, 1.0), even(present))


@dataclass
class PSR(Pit):

    environment: ArchiveAutoReset
    k: float
    num_lengths: int
    floor: float
    gamma: float
    gae_lambda: float
    allocate: Callable[[Array, Array, float, Array], Array]

    @property
    def num_placed(self) -> int:
        return round((1.0 - 1.0 / self.k) * self.environment.num_envs)

    def init(self, key: Key, state: PyTree) -> Ledger:
        capacity = self.environment.capacity
        return Ledger(
            lengths=jnp.full(self.num_lengths, -1, jnp.int32),
            lengths_cursor=jnp.int32(0),
            scores=jnp.zeros(capacity, jnp.float32),
            scored=jnp.zeros(capacity, bool),
            restored_from=jnp.full(self.environment.num_envs, -1, jnp.int32),
            archive_cursor=jnp.int32(0),
        )

    def survival(self, ledger: Ledger, times: Array) -> tuple[Array, Array]:
        known = ledger.lengths >= 0
        num_known = known.sum()
        ordered = jnp.sort(ledger.lengths)
        ended = jnp.searchsorted(ordered, times, side="right") - (self.num_lengths - num_known)
        alive = jnp.where(num_known > 0, 1.0 - ended / jnp.maximum(num_known, 1), 1.0)
        mean_length = jnp.where(
            num_known > 0, jnp.where(known, ledger.lengths, 0).sum() / jnp.maximum(num_known, 1), 1.0
        )
        return alive, jnp.maximum(mean_length, 1.0)

    def update(
        self, ledger: Ledger, key: Key, transitions: Transition, algorithm_state: PyTree
    ) -> Ledger:
        values = transitions.aux["value"]
        advantages, _ = generalized_advantage_estimator(
            jax.tree.map(lambda leaf: leaf[:-1], transitions),
            values[:-1],
            values[-1],
            self.gamma,
            self.gae_lambda,
        )
        done = transitions.second.done[:-1]
        num_steps = done.shape[0]
        lanes = jnp.arange(self.environment.num_envs)

        ends = done & (lanes >= self.num_placed)
        slots = jnp.where(
            ends, (ledger.lengths_cursor + jnp.cumsum(ends.reshape(-1)).reshape(ends.shape) - 1) % self.num_lengths, self.num_lengths
        )
        lengths = ledger.lengths.at[slots.reshape(-1)].set(
            (transitions.first.info["time"][:-1] + 1).reshape(-1), mode="drop"
        )

        steps = jnp.arange(num_steps)[:, None]
        cut = done.at[0].set(False)
        before = jnp.cumsum(cut, axis=0) - cut
        segment = (steps >= 1) & (before == 0) & (ledger.restored_from >= 0)
        power = jnp.where(segment, advantages.astype(jnp.float32) ** 2, 0.0).sum(axis=0)
        counted = segment.sum(axis=0)
        measured = counted > 0
        target = jnp.where(measured, ledger.restored_from, self.environment.capacity)
        sums = jnp.zeros(self.environment.capacity).at[target].add(power / jnp.maximum(counted, 1), mode="drop")
        hits = jnp.zeros(self.environment.capacity).at[target].add(1.0, mode="drop")

        ledger = ledger.replace(
            lengths=lengths,
            lengths_cursor=(ledger.lengths_cursor + ends.sum()) % self.num_lengths,
            scores=jnp.where(hits > 0, sums / jnp.maximum(hits, 1.0), ledger.scores),
            scored=ledger.scored | (hits > 0),
        )
        if self.num_placed > 0:
            self.report(ledger, transitions.second.info["time"][0, : self.num_placed])
        return ledger

    def report(self, ledger: Ledger, times: Array) -> None:
        alive, mean_length = self.survival(ledger, times)
        lox.log(
            {
                "replay/restore_time": times.astype(jnp.float32).mean(),
                "replay/restore_survival": alive.mean(),
                "replay/rho_length": mean_length,
            }
        )

    def probabilities(self, ledger: Ledger, times: Array) -> Array:
        capacity = times.shape[0]
        filled = times >= 0
        order = jnp.argsort(times)
        ordered = times[order]
        starts = jnp.concatenate([jnp.ones(1, bool), ordered[1:] != ordered[:-1]])
        unit = jnp.zeros(capacity, jnp.int32).at[order].set(jnp.cumsum(starts) - 1)

        def pool(values):
            return jax.ops.segment_sum(jnp.where(filled, values, 0.0), unit, capacity)

        count = pool(jnp.ones(capacity))
        present = count > 0
        known = ledger.scored & filled
        default = jnp.where(
            known.any(), jnp.where(known, ledger.scores, 0.0).sum() / jnp.maximum(known.sum(), 1), 1.0
        )
        gain = pool(jnp.where(known, ledger.scores, default)) / jnp.maximum(count, 1.0)
        unit_time = jax.ops.segment_max(jnp.where(filled, times, -1), unit, capacity)
        alive, mean_length = self.survival(ledger, unit_time)
        num_from_start = self.environment.num_envs - self.num_placed
        units = self.allocate(
            alive * gain, num_from_start * alive / mean_length, self.num_placed, present
        )
        units = (1.0 - self.floor) * units + self.floor * even(present)
        return jnp.where(filled, units[unit] / jnp.maximum(count[unit], 1.0), 0.0)

    def select(self, key: Key, ledger: Ledger, times: Array) -> Array:
        probabilities = self.probabilities(ledger, times)
        stocked = probabilities.sum() > 0
        slots = jax.random.choice(
            key, times.shape[0], (self.num_placed,), p=jnp.where(stocked, probabilities, 1.0)
        )
        slots = jnp.where(stocked, slots, -1).astype(jnp.int32)
        return jnp.full(self.environment.num_envs, -1, jnp.int32).at[: self.num_placed].set(slots)

    def __call__(self, key: Key, state):
        ledger = state.pit_state
        (node,) = [
            node
            for node in jax.tree.leaves(
                state.environment_state, is_leaf=lambda node: isinstance(node, ArchiveAutoResetState)
            )
            if isinstance(node, ArchiveAutoResetState)
        ]
        capacity = self.environment.capacity
        written = (jnp.arange(capacity) - ledger.archive_cursor) % capacity < (
            node.cursor - ledger.archive_cursor
        ) % capacity
        ledger = ledger.replace(scored=ledger.scored & ~written, archive_cursor=node.cursor)
        slots = self.select(key, ledger, node.times)

        def restart(held):
            if isinstance(held, ArchiveAutoResetState):
                return self.environment.update(held, key, slots=slots)
            return held

        return state.replace(
            environment_state=jax.tree.map(
                restart,
                state.environment_state,
                is_leaf=lambda held: isinstance(held, ArchiveAutoResetState),
            ),
            pit_state=ledger.replace(restored_from=slots),
        )


def make(
    algorithm: Algorithm,
    environment: ArchiveAutoReset,
    k: float,
    num_lengths: int,
    floor: float,
    gamma: float,
    gae_lambda: float,
    allocate: Callable[[Array, Array, float, Array], Array] = water_filling,
) -> tuple[Algorithm, ArchiveAutoReset, PSR, Lap]:
    assert isinstance(environment, ArchiveAutoReset), "PSR restarts from an ArchiveAutoReset"
    pit = PSR(environment, k, num_lengths, floor, gamma, gae_lambda, allocate)
    return algorithm, environment, pit, Lap()
