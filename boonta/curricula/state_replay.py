from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
from flax import struct

from boonta.algorithms import Algorithm
from boonta.algorithms.advantage_estimators import generalized_advantage_estimator
from boonta.environments.wrappers.state_buffer import StateBuffer, StateBufferState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition
from boonta.utils.typing import Environment


@struct.dataclass
class Ledger:
    reach: Array
    visits: Array
    power: Array


def uniform(worth: Array, committed: Array, budget: float, filled: Array) -> Array:
    return filled / jnp.maximum(filled.sum(), 1)


def proportional(worth: Array, committed: Array, budget: float, filled: Array) -> Array:
    weights = jnp.where(filled, worth, 0.0)
    total = weights.sum()
    return jnp.where(
        total > 0, weights / jnp.where(total > 0, total, 1.0), uniform(worth, committed, budget, filled)
    )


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
    return jnp.where(
        total > 0, filling / jnp.where(total > 0, total, 1.0), uniform(worth, committed, budget, filled)
    )


def depth_bins(depths: Array, span: Array, num_bins: int) -> Array:
    return jnp.minimum(depths * num_bins // jnp.maximum(span, 1), num_bins - 1)


def find_buffer(environment_state: PyTree) -> StateBufferState:
    (node,) = [
        node
        for node in jax.tree.leaves(
            environment_state, is_leaf=lambda node: isinstance(node, StateBufferState)
        )
        if isinstance(node, StateBufferState)
    ]
    return node


@dataclass
class StateReplay(Pit):
    """Restarts the buffer's restored envs at every rollout from stored states, chosen by depth bin.

    The bins split the depths the buffer holds into `num_bins` equal widths. `allocate` turns each
    bin's worth (reach of the start distribution times advantage power) into restart probabilities:
    `uniform` is USR, `proportional` and `water_filling` are PSR. Within a bin, states are uniform.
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
        self.report(ledger, transitions.first.info["depth"][0])
        return ledger

    def report(self, ledger: Ledger, depth: Array) -> None:
        num_restored = self.environment.num_restored
        if num_restored == 0:
            return
        density = ledger.reach / jnp.maximum(ledger.reach.sum(), 1e-30)
        restored = jnp.clip(depth[:num_restored], 0, self.max_depth - 1)
        lox.log(
            {
                "replay/restore_depth": restored.astype(jnp.float32).mean(),
                "replay/restore_reach": density[restored].mean()
                / jnp.maximum((density**2).sum(), 1e-30),
                "replay/rho_depth": (density * jnp.arange(self.max_depth)).sum(),
            }
        )

    def probabilities(self, ledger: Ledger, depths: Array) -> Array:
        filled_slots = depths >= 0
        span = jnp.max(depths) + 1
        slot_bins = depth_bins(jnp.maximum(depths, 0), span, self.num_bins)
        counts = jnp.zeros(self.num_bins).at[slot_bins].add(filled_slots.astype(jnp.float32))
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
        bins = (1.0 - self.floor) * bins + self.floor * filled / jnp.maximum(filled.sum(), 1)
        return jnp.where(filled_slots, bins[slot_bins] / jnp.maximum(counts[slot_bins], 1.0), 0.0)

    def __call__(self, key: Key, state):
        num_restored = self.environment.num_restored
        if num_restored == 0:
            return state
        node = find_buffer(state.environment_state)
        probabilities = self.probabilities(state.pit_state, node.depths)
        stocked = probabilities.sum() > 0
        slots = jax.random.choice(
            key,
            self.environment.capacity,
            (num_restored,),
            p=jnp.where(stocked, probabilities, 1.0),
        ).astype(jnp.int32)
        node, obs = self.environment.restore(
            node, jnp.where(stocked, slots, -1), state.timestep.obs
        )
        environment_state = jax.tree.map(
            lambda held: node if isinstance(held, StateBufferState) else held,
            state.environment_state,
            is_leaf=lambda held: isinstance(held, StateBufferState),
        )
        timestep = state.timestep.replace(
            obs=obs, info={**state.timestep.info, "depth": node.depth}
        )
        return state.replace(environment_state=environment_state, timestep=timestep)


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
) -> tuple[Algorithm, StateBuffer, StateReplay, Lap]:
    num_restored = round((1.0 - 1.0 / k) * environment.num_envs)
    pit = StateReplay(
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
