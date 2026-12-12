from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct

from boonta.algorithms import Algorithm
from boonta.algorithms.advantage_estimators import generalized_advantage_estimator
from boonta.environments.wrappers import StateBuffer
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition
from boonta.utils.typing import Environment

from .usr import binned, depth_bins, find_buffer, restart, restored_depths, spread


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
    """Prioritized State Replay: USR's restarts, with depth bins weighed by their worth.

    A bin's worth is the start distribution's reach into it times the advantage power measured
    there. `allocate` turns worth into restart probabilities, given the samples the start
    distribution already commits to each bin and the restarts there are to give. A `floor` of the
    probability stays uniform over the filled bins.
    """

    environment: StateBuffer
    num_bins: int
    max_depth: int
    rate: float
    floor: float
    gamma: float
    gae_lambda: float
    allocate: Callable[[Array, Array, float, Array], Array]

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
        from_start = jnp.arange(self.environment.num_envs) >= self.environment.num_restored
        zeros = jnp.zeros(self.max_depth, jnp.float32)
        decay = 1.0 - self.rate

        def tally(value):
            return zeros.at[depth.reshape(-1)].add(jnp.broadcast_to(value, depth.shape).reshape(-1))

        ledger = Ledger(
            reach=decay * ledger.reach + tally(from_start.astype(jnp.float32)),
            visits=decay * ledger.visits + tally(1.0),
            power=decay * ledger.power
            + tally(advantages.reshape(depth.shape).astype(jnp.float32) ** 2),
        )
        if self.environment.num_restored > 0:
            self.report(ledger, restored_depths(self.environment, transitions))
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
        slot_bins, counts, span = binned(depths, self.num_bins)
        filled = counts > 0
        unit_bins = depth_bins(jnp.arange(self.max_depth), span, self.num_bins)

        def pool(values):
            return jnp.zeros(self.num_bins).at[unit_bins].add(values)

        reach = pool(ledger.reach)
        reach = reach / jnp.maximum(reach.sum(), 1e-30)
        gain = pool(ledger.power) / jnp.maximum(pool(ledger.visits), 1e-30)
        num_from_start = self.environment.num_envs - self.environment.num_restored
        bins = self.allocate(
            reach * gain, num_from_start * reach, self.environment.num_restored, filled
        )
        bins = (1.0 - self.floor) * bins + self.floor * even(filled)
        return spread(bins, depths, slot_bins, counts)

    def __call__(self, key: Key, state):
        if self.environment.num_restored == 0:
            return state
        node = find_buffer(state.environment_state)
        return restart(
            key, self.environment, state, node, self.probabilities(state.pit_state, node.depths)
        )


def make(
    algorithm: Algorithm,
    environment: Environment,
    k: float,
    capacity: int,
    stride: int,
    num_bins: int,
    max_depth: int,
    rate: float,
    floor: float,
    gamma: float,
    gae_lambda: float,
    allocate: Callable[[Array, Array, float, Array], Array] = water_filling,
) -> tuple[Algorithm, StateBuffer, PSR, Lap]:
    num_restored = round((1.0 - 1.0 / k) * environment.num_envs)
    pit = PSR(
        StateBuffer(environment, capacity=capacity, stride=stride, num_restored=num_restored),
        num_bins=num_bins,
        max_depth=max_depth,
        rate=rate,
        floor=floor,
        gamma=gamma,
        gae_lambda=gae_lambda,
        allocate=allocate,
    )
    return algorithm, pit.environment, pit, Lap()
