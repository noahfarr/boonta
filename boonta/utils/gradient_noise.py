from typing import NamedTuple

import jax
import jax.numpy as jnp
import lox
import optax

from .typing import Array, PyTree


class GradientNoiseState(NamedTuple):
    previous: PyTree
    ema_variance: Array
    ema_signal: Array
    steps: Array


def log_gradient_noise(
    batch_size: int,
    prefix: str = "optimizer",
    decay: float = 0.9,
) -> optax.GradientTransformation:
    assert batch_size >= 1, f"Expected batch_size ({batch_size}) to be at least 1."
    assert 0.0 <= decay < 1.0, f"Expected decay ({decay}) in [0, 1)."

    def init_fn(params: PyTree) -> GradientNoiseState:
        return GradientNoiseState(
            previous=jax.tree.map(
                lambda leaf: jnp.zeros_like(leaf, jnp.float32), params
            ),
            ema_variance=jnp.float32(0.0),
            ema_signal=jnp.float32(0.0),
            steps=jnp.int32(0),
        )

    def update_fn(
        updates: PyTree,
        state: GradientNoiseState,
        params: PyTree | None = None,
    ) -> tuple[PyTree, GradientNoiseState]:
        del params
        current = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), updates)
        has_previous = state.steps > 0
        diff_sq = sum(
            jax.tree.leaves(
                jax.tree.map(
                    lambda cur, prev: jnp.sum((cur - prev) ** 2),
                    current,
                    state.previous,
                )
            ),
            jnp.float32(0.0),
        )
        dot = sum(
            jax.tree.leaves(
                jax.tree.map(
                    lambda cur, prev: jnp.sum(cur * prev),
                    current,
                    state.previous,
                )
            ),
            jnp.float32(0.0),
        )
        variance_sample = jnp.float32(0.5 * batch_size) * diff_sq
        ema_variance = jnp.where(
            has_previous,
            jnp.float32(decay) * state.ema_variance
            + jnp.float32(1.0 - decay) * variance_sample,
            state.ema_variance,
        )
        ema_signal = jnp.where(
            has_previous,
            jnp.float32(decay) * state.ema_signal + jnp.float32(1.0 - decay) * dot,
            state.ema_signal,
        )
        pairs = jnp.maximum(state.steps, 1).astype(jnp.float32)
        correction = jnp.float32(1.0) - jnp.power(jnp.float32(decay), pairs)
        variance = ema_variance / correction
        signal = ema_signal / correction
        positive_signal = jnp.maximum(signal, jnp.float32(0.0))
        b_noise = jnp.where(
            has_previous & (signal > 0.0),
            variance / jnp.maximum(signal, jnp.float32(1e-12)),
            jnp.float32(jnp.nan),
        )
        snr = jnp.where(
            has_previous & (variance > 0.0),
            (jnp.float32(batch_size) * positive_signal)
            / jnp.maximum(variance, jnp.float32(1e-12)),
            jnp.float32(jnp.nan),
        )
        total_energy = positive_signal + variance / jnp.float32(batch_size)
        cosine = jnp.where(
            has_previous & (total_energy > 0.0),
            jnp.sqrt(positive_signal / jnp.maximum(total_energy, jnp.float32(1e-12))),
            jnp.float32(jnp.nan),
        )
        lox.log(
            {
                f"{prefix}/b_noise": b_noise,
                f"{prefix}/gradient_snr": snr,
                f"{prefix}/gradient_cosine": cosine,
            }
        )
        next_state = GradientNoiseState(
            previous=current,
            ema_variance=ema_variance,
            ema_signal=ema_signal,
            steps=state.steps + jnp.int32(1),
        )
        return updates, next_state

    return optax.GradientTransformation(init_fn, update_fn)
