from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox

from boonta.algorithms import Algorithm
from boonta.environments.wrappers import StateBuffer, StateBufferState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key, PyTree, Transition
from boonta.utils.typing import Environment


def depth_bins(depths: Array, span: Array, num_bins: int) -> Array:
    return jnp.minimum(depths * num_bins // jnp.maximum(span, 1), num_bins - 1)


def binned(depths: Array, num_bins: int) -> tuple[Array, Array, Array]:
    """The bin of every stored state, the number of states in each bin, and the span of depths the
    bins split into equal widths. Empty slots hold depth -1."""
    span = jnp.max(depths) + 1
    slot_bins = depth_bins(jnp.maximum(depths, 0), span, num_bins)
    counts = jnp.zeros(num_bins).at[slot_bins].add((depths >= 0).astype(jnp.float32))
    return slot_bins, counts, span


def spread(bins: Array, depths: Array, slot_bins: Array, counts: Array) -> Array:
    """Slot probabilities that give each bin its probability, uniform over the states inside it."""
    return jnp.where(depths >= 0, bins[slot_bins] / jnp.maximum(counts[slot_bins], 1.0), 0.0)


def find_buffer(environment_state: PyTree) -> StateBufferState:
    (node,) = [
        node
        for node in jax.tree.leaves(
            environment_state, is_leaf=lambda node: isinstance(node, StateBufferState)
        )
        if isinstance(node, StateBufferState)
    ]
    return node


def restart(key: Key, environment: StateBuffer, state, node: StateBufferState, probabilities: Array):
    """Restores the buffer's restored envs from slots drawn with `probabilities`, and hands the
    podracer their observations, so the next rollout starts at the stored states."""
    stocked = probabilities.sum() > 0
    slots = jax.random.choice(
        key,
        environment.capacity,
        (environment.num_restored,),
        p=jnp.where(stocked, probabilities, 1.0),
    ).astype(jnp.int32)
    node, obs = environment.restore(node, jnp.where(stocked, slots, -1), state.timestep.obs)
    environment_state = jax.tree.map(
        lambda held: node if isinstance(held, StateBufferState) else held,
        state.environment_state,
        is_leaf=lambda held: isinstance(held, StateBufferState),
    )
    timestep = state.timestep.replace(obs=obs, info={**state.timestep.info, "depth": node.depth})
    return state.replace(environment_state=environment_state, timestep=timestep)


def restored_depths(environment: StateBuffer, transitions: Transition) -> Array:
    """The depths the restored envs started the rollout at."""
    return transitions.first.info["depth"][0, : environment.num_restored]


@dataclass
class USR(Pit):
    """Uniform State Replay: restarts the buffer's restored envs at every rollout from stored
    states, uniform over depth bins and uniform within each bin. The bins split the depths the
    buffer holds into `num_bins` equal widths."""

    environment: StateBuffer
    num_bins: int

    def update(self, state: PyTree, key: Key, transitions: Transition, algorithm_state: PyTree):
        if self.environment.num_restored > 0:
            depths = restored_depths(self.environment, transitions)
            lox.log({"replay/restore_depth": depths.astype(jnp.float32).mean()})
        return state

    def probabilities(self, depths: Array) -> Array:
        slot_bins, counts, _ = binned(depths, self.num_bins)
        filled = counts > 0
        return spread(filled / jnp.maximum(filled.sum(), 1), depths, slot_bins, counts)

    def __call__(self, key: Key, state):
        if self.environment.num_restored == 0:
            return state
        node = find_buffer(state.environment_state)
        return restart(key, self.environment, state, node, self.probabilities(node.depths))


def make(
    algorithm: Algorithm,
    environment: Environment,
    k: float,
    capacity: int,
    stride: int,
    num_bins: int,
) -> tuple[Algorithm, StateBuffer, USR, Lap]:
    num_restored = round((1.0 - 1.0 / k) * environment.num_envs)
    pit = USR(
        StateBuffer(environment, capacity=capacity, stride=stride, num_restored=num_restored),
        num_bins=num_bins,
    )
    return algorithm, pit.environment, pit, Lap()
