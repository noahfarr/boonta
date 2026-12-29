from typing import NamedTuple

import jax
import jax.numpy as jnp
import lox
import optax

from .typing import Array


class LogGradientNoiseState(NamedTuple):
    count: Array
    previous_updates: optax.Updates
    variance_ema: Array
    signal_ema: Array


def log_gradient_noise(
    batch_size: int,
    prefix: str = "optimizer",
    decay: float = 0.9,
    debias: bool = True,
    eps: float = 1e-12,
    accumulator_dtype: jax.typing.DTypeLike = jnp.float32,
) -> optax.GradientTransformation:
    assert batch_size >= 1, f"Expected batch_size ({batch_size}) to be at least 1."
    assert 0.0 <= decay < 1.0, f"Expected decay ({decay}) in [0, 1)."
    accumulator_dtype = jax.dtypes.canonicalize_dtype(accumulator_dtype)

    def init_fn(params: optax.Params) -> LogGradientNoiseState:
        return LogGradientNoiseState(
            count=jnp.zeros([], jnp.int32),
            previous_updates=optax.tree.zeros_like(params, dtype=accumulator_dtype),
            variance_ema=jnp.zeros([], jnp.float32),
            signal_ema=jnp.zeros([], jnp.float32),
        )

    def update_fn(
        updates: optax.Updates,
        state: LogGradientNoiseState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, LogGradientNoiseState]:
        del params
        current = optax.tree.cast(updates, accumulator_dtype)
        has_previous = state.count > 0
        diff = optax.tree.sub(current, state.previous_updates)
        diff_sq = optax.tree.norm(diff, squared=True).astype(jnp.float32)
        dot = jnp.asarray(optax.tree.vdot(current, state.previous_updates), jnp.float32)
        variance_sample = jnp.asarray(0.5 * batch_size, jnp.float32) * diff_sq
        variance_ema = jnp.where(
            has_previous,
            optax.tree.update_moment(variance_sample, state.variance_ema, decay, 1),
            state.variance_ema,
        )
        signal_ema = jnp.where(
            has_previous,
            optax.tree.update_moment(dot, state.signal_ema, decay, 1),
            state.signal_ema,
        )
        pair_count = jnp.maximum(state.count, 1)
        if debias:
            variance = optax.tree.bias_correction(variance_ema, decay, pair_count)
            signal = optax.tree.bias_correction(signal_ema, decay, pair_count)
        else:
            variance = variance_ema
            signal = signal_ema
        positive_signal = jnp.maximum(signal, jnp.float32(0.0))
        b_noise = jnp.where(
            has_previous & (signal > 0.0),
            variance / jnp.maximum(signal, jnp.float32(eps)),
            jnp.float32(jnp.nan),
        )
        snr = jnp.where(
            has_previous & (variance > 0.0),
            (jnp.float32(batch_size) * positive_signal)
            / jnp.maximum(variance, jnp.float32(eps)),
            jnp.float32(jnp.nan),
        )
        total_energy = positive_signal + variance / jnp.float32(batch_size)
        cosine = jnp.where(
            has_previous & (total_energy > 0.0),
            jnp.sqrt(positive_signal / jnp.maximum(total_energy, jnp.float32(eps))),
            jnp.float32(jnp.nan),
        )
        lox.log(
            {
                f"{prefix}/b_noise": b_noise,
                f"{prefix}/gradient_snr": snr,
                f"{prefix}/gradient_cosine": cosine,
            }
        )
        count_inc = optax.safe_increment(state.count)
        return updates, LogGradientNoiseState(
            count=count_inc,
            previous_updates=current,
            variance_ema=variance_ema,
            signal_ema=signal_ema,
        )

    return optax.GradientTransformation(init_fn, update_fn)
