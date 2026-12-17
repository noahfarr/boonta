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


def _find_innovations(tree: PyTree) -> list[Array]:
    found = []
    if isinstance(tree, dict):
        for key, value in tree.items():
            if key == "innovation":
                found.append(value)
            else:
                found.extend(_find_innovations(value))
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            found.extend(_find_innovations(value))
    return found


@dataclass
class Innovation:
    coefficient: float

    def __call__(
        self, variables: PyTree, dones: Array | None = None, **kwargs
    ) -> Array:
        leaves = _find_innovations(variables.get("intermediates", {}))
        if not leaves:
            return jnp.float32(0.0)
        losses = []
        for leaf in leaves:
            nll = leaf.astype(jnp.float32)
            if dones is not None:
                valid = 1.0 - dones.astype(jnp.float32)
                extra = nll.ndim - valid.ndim
                valid = jnp.broadcast_to(
                    jnp.reshape(valid, (1,) * extra + valid.shape), nll.shape
                )
                losses.append(jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0))
            else:
                losses.append(jnp.mean(nll))
        innovation = sum(losses) / len(losses)
        lox.log({"auxiliary_loss/innovation": innovation})
        return self.coefficient * innovation
