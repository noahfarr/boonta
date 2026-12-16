from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lox
import numpy as np

from boonta.utils.typing import Array, PyTree


@dataclass
class DR3:
    coefficient: float

    def __call__(
        self, variables: PyTree, dones: Array | None = None, **kwargs
    ) -> Array:
        features = variables["intermediates"]["features"].astype(jnp.float32)
        assert features.ndim == 3, (
            f"DR3 pairs each state's features with the next state's, so it needs "
            f"them as (batch, time, width) trajectories, but got shape {features.shape}. "
            f"An algorithm that shuffles single transitions into minibatches has "
            f"no next state to pair with."
        )
        done = dones[:, 1:].astype(jnp.float32)
        similarity = jnp.sum(features[:, :-1] * features[:, 1:], axis=-1)
        dr3 = jnp.sum(similarity * (1.0 - done)) / jnp.maximum(jnp.sum(1.0 - done), 1.0)
        lox.log({"auxiliary_loss/dr3": dr3})
        return self.coefficient * dr3


def kl(dist: PyTree, reference: PyTree, **kwargs) -> Array:
    return dist.kl_divergence(reference)


def k3(dist: PyTree, reference: PyTree, actions: Array, **kwargs) -> Array:
    log_ratio = reference.log_prob(actions) - dist.log_prob(actions)
    return jnp.exp(log_ratio) - log_ratio - 1.0


@dataclass
class Anchor:
    params: PyTree
    coefficient: float
    divergence: Callable = kl

    def __post_init__(self):
        self.params = jax.tree.map(
            lambda leaf: (
                np.asarray(leaf)
                if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer)
                else leaf
            ),
            self.params,
        )

    def __call__(
        self,
        dist: PyTree,
        apply: Callable,
        params: PyTree,
        mask: Array = 1.0,
        **kwargs,
    ) -> Array:
        divergence = self.divergence(
            dist=dist, reference=apply({**params, **self.params}), **kwargs
        )
        weights = jnp.broadcast_to(
            jnp.reshape(
                mask, jnp.shape(mask) + (1,) * (divergence.ndim - jnp.ndim(mask))
            ),
            divergence.shape,
        )
        divergence = (divergence * weights).sum() / jnp.maximum(weights.sum(), 1.0)
        lox.log({"auxiliary_loss/anchor_divergence": divergence})
        return self.coefficient * divergence
