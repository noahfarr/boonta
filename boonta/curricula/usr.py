from dataclasses import dataclass

import jax
import jax.numpy as jnp

from boonta.algorithms import Algorithm
from boonta.environments.wrappers import ArchiveAutoReset, ArchiveAutoResetState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key


@dataclass
class USR(Pit):
    """Uniform State Replay: at every rollout, cuts a share 1 - 1/k of the envs into archived
    states, uniform over `num_bins` equal widths of episode step and uniform within each."""

    environment: ArchiveAutoReset
    k: float
    num_bins: int

    def select(self, key: Key, depths: Array) -> Array:
        filled = depths >= 0
        bins = jnp.minimum(
            jnp.maximum(depths, 0) * self.num_bins // (jnp.max(depths) + 1), self.num_bins - 1
        )
        counts = jnp.zeros(self.num_bins).at[bins].add(filled)
        weights = jnp.where(filled, 1.0 / jnp.maximum(counts[bins], 1.0), 0.0)
        weights = weights / jnp.maximum(weights.sum(), 1e-30)
        num_placed = round((1.0 - 1.0 / self.k) * self.environment.num_envs)
        slots = jax.random.choice(
            key, depths.shape[0], (num_placed,), p=jnp.where(filled.any(), weights, 1.0)
        )
        slots = jnp.where(filled.any(), slots, -1).astype(jnp.int32)
        return jnp.full(self.environment.num_envs, -1, jnp.int32).at[:num_placed].set(slots)

    def __call__(self, key: Key, state):
        def restart(node):
            if isinstance(node, ArchiveAutoResetState):
                return self.environment.update(node, key, slots=self.select(key, node.depths))
            return node

        return state.replace(
            environment_state=jax.tree.map(
                restart,
                state.environment_state,
                is_leaf=lambda node: isinstance(node, ArchiveAutoResetState),
            )
        )


def make(
    algorithm: Algorithm, environment: ArchiveAutoReset, k: float, num_bins: int
) -> tuple[Algorithm, ArchiveAutoReset, USR, Lap]:
    assert isinstance(environment, ArchiveAutoReset), "USR restarts from an ArchiveAutoReset"
    return algorithm, environment, USR(environment, k, num_bins), Lap()
