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
    reach: Array
    visits: Array
    power: Array


def even(filled: Array) -> Array:
    return filled / jnp.maximum(filled.sum(), 1)


def proportional(worth: Array, committed: Array, budget: float, filled: Array) -> Array:
    """Restarts in proportion to each bin's worth."""
    weights = jnp.where(filled, worth, 0.0)
    total = weights.sum()
    return jnp.where(total > 0, weights / jnp.where(total > 0, total, 1.0), even(filled))


def water_filling(worth: Array, committed: Array, budget: float, filled: Array) -> Array:
    """Restarts that bring each bin's samples, the start distribution's included, to a level times
    the square root of its worth, where the restarts add up to the budget."""
    root = jnp.sqrt(jnp.where(filled, worth, 0.0))
    committed = jnp.where(filled, committed, 0.0)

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
    return jnp.where(total > 0, filling / jnp.where(total > 0, total, 1.0), even(filled))


@dataclass
class PSR(Pit):
    """Prioritized State Replay: at every rollout, cuts a share 1 - 1/k of the envs into archived
    states, chosen by depth bin and uniform within each bin.

    A bin's worth is the start distribution's reach into it times the advantage power measured
    there. `allocate` turns worth into bin probabilities, given the samples the envs playing from
    the start distribution already commit to each bin and the restarts to give. A `floor` of the
    probability stays uniform over the filled bins.
    """

    environment: ArchiveAutoReset
    k: float
    num_bins: int
    max_depth: int
    rate: float
    floor: float
    gamma: float
    gae_lambda: float
    allocate: Callable[[Array, Array, float, Array], Array]

    @property
    def num_placed(self) -> int:
        return round((1.0 - 1.0 / self.k) * self.environment.num_envs)

    def init(self, key: Key, state: PyTree) -> Ledger:
        zeros = jnp.zeros(self.max_depth, jnp.float32)
        return Ledger(reach=zeros, visits=zeros, power=zeros)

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
        depth = jnp.clip(transitions.first.info["depth"][:-1], 0, self.max_depth - 1)
        from_start = jnp.arange(self.environment.num_envs) >= self.num_placed
        zeros = jnp.zeros(self.max_depth, jnp.float32)
        decay = 1.0 - self.rate

        # A cut into the archive, like a time limit, truncates its transition and leaves no advantage.
        kept = ~transitions.second.truncated[:-1].reshape(depth.shape)

        def tally(value):
            value = jnp.where(kept, jnp.broadcast_to(value, depth.shape), 0.0)
            return zeros.at[depth.reshape(-1)].add(value.reshape(-1))

        ledger = Ledger(
            reach=decay * ledger.reach + tally(from_start.astype(jnp.float32)),
            visits=decay * ledger.visits + tally(1.0),
            power=decay * ledger.power
            + tally(advantages.reshape(depth.shape).astype(jnp.float32) ** 2),
        )
        if self.num_placed > 0:
            self.report(ledger, transitions.second.info["depth"][0, : self.num_placed])
        return ledger

    def report(self, ledger: Ledger, depths: Array) -> None:
        density = ledger.reach / jnp.maximum(ledger.reach.sum(), 1e-30)
        depths = jnp.clip(depths, 0, self.max_depth - 1)
        lox.log(
            {
                "replay/restore_depth": depths.astype(jnp.float32).mean(),
                "replay/restore_reach": density[depths].mean()
                / jnp.maximum((density**2).sum(), 1e-30),
                "replay/rho_depth": (density * jnp.arange(self.max_depth)).sum(),
            }
        )

    def probabilities(self, ledger: Ledger, depths: Array) -> Array:
        filled_slots = depths >= 0
        span = jnp.max(depths) + 1

        def bin_of(depth):
            return jnp.minimum(depth * self.num_bins // jnp.maximum(span, 1), self.num_bins - 1)

        slot_bins = bin_of(jnp.maximum(depths, 0))
        counts = jnp.zeros(self.num_bins).at[slot_bins].add(filled_slots.astype(jnp.float32))
        filled = counts > 0
        unit_bins = bin_of(jnp.arange(self.max_depth))

        def pool(values):
            return jnp.zeros(self.num_bins).at[unit_bins].add(values)

        reach = pool(ledger.reach)
        reach = reach / jnp.maximum(reach.sum(), 1e-30)
        gain = pool(ledger.power) / jnp.maximum(pool(ledger.visits), 1e-30)
        num_from_start = self.environment.num_envs - self.num_placed
        bins = self.allocate(reach * gain, num_from_start * reach, self.num_placed, filled)
        bins = (1.0 - self.floor) * bins + self.floor * even(filled)
        return jnp.where(filled_slots, bins[slot_bins] / jnp.maximum(counts[slot_bins], 1.0), 0.0)

    def select(self, key: Key, ledger: Ledger, depths: Array) -> Array:
        probabilities = self.probabilities(ledger, depths)
        stocked = probabilities.sum() > 0
        slots = jax.random.choice(
            key, depths.shape[0], (self.num_placed,), p=jnp.where(stocked, probabilities, 1.0)
        )
        slots = jnp.where(stocked, slots, -1).astype(jnp.int32)
        return jnp.full(self.environment.num_envs, -1, jnp.int32).at[: self.num_placed].set(slots)

    def __call__(self, key: Key, state):
        def restart(node):
            if isinstance(node, ArchiveAutoResetState):
                slots = self.select(key, state.pit_state, node.depths)
                return self.environment.update(node, key, slots=slots)
            return node

        return state.replace(
            environment_state=jax.tree.map(
                restart,
                state.environment_state,
                is_leaf=lambda node: isinstance(node, ArchiveAutoResetState),
            )
        )


def make(
    algorithm: Algorithm,
    environment: ArchiveAutoReset,
    k: float,
    num_bins: int,
    max_depth: int,
    rate: float,
    floor: float,
    gamma: float,
    gae_lambda: float,
    allocate: Callable[[Array, Array, float, Array], Array] = water_filling,
) -> tuple[Algorithm, ArchiveAutoReset, PSR, Lap]:
    assert isinstance(environment, ArchiveAutoReset), "PSR restarts from an ArchiveAutoReset"
    pit = PSR(environment, k, num_bins, max_depth, rate, floor, gamma, gae_lambda, allocate)
    return algorithm, environment, pit, Lap()
