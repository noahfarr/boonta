from dataclasses import dataclass

import jax
import jax.numpy as jnp

from boonta.algorithms import Algorithm
from boonta.environments.wrappers import ArchiveAutoReset, ArchiveAutoResetState
from boonta.podracers.podracer import Lap, Pit
from boonta.utils import Array, Key


@dataclass
class USR(Pit):

    environment: ArchiveAutoReset
    k: float

    def weights(self, times: Array) -> Array:
        ordered = jnp.sort(times)
        same = jnp.searchsorted(ordered, times, side="right") - jnp.searchsorted(
            ordered, times, side="left"
        )
        weights = jnp.where(times >= 0, 1.0 / jnp.maximum(same, 1), 0.0)
        return weights / jnp.maximum(weights.sum(), 1e-30)

    def rho_mask(self) -> Array:
        num_envs = self.environment.num_envs
        return jnp.arange(num_envs) >= round((1.0 - 1.0 / self.k) * num_envs)

    def __call__(self, key: Key, state):
        def restart(node):
            if isinstance(node, ArchiveAutoResetState):
                return self.environment.update(
                    node, key, weights=self.weights(node.times), rho_mask=self.rho_mask()
                )
            return node

        return state.replace(
            environment_state=jax.tree.map(
                restart,
                state.environment_state,
                is_leaf=lambda node: isinstance(node, ArchiveAutoResetState),
            )
        )


def make(
    algorithm: Algorithm, environment: ArchiveAutoReset, k: float
) -> tuple[Algorithm, ArchiveAutoReset, USR, Lap]:
    assert isinstance(environment, ArchiveAutoReset), "USR restarts from an ArchiveAutoReset"
    return algorithm, environment, USR(environment, k), Lap()
