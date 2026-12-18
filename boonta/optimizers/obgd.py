from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from boonta.utils.typing import Array, PyTree


class ObGDState(NamedTuple):
    count: Array
    eligibility_trace: PyTree


class AdaptiveObGDState(NamedTuple):
    count: Array
    eligibility_trace: PyTree
    nu: PyTree


def obgd(
    learning_rate: optax.ScalarOrSchedule = 1.0,
    kappa: float = 2.0,
) -> optax.GradientTransformationExtraArgs:
    def init_fn(params: PyTree) -> ObGDState:
        return ObGDState(
            count=jnp.zeros((), jnp.int32),
            eligibility_trace=optax.tree.zeros_like(params),
        )

    def update_fn(
        updates: PyTree,
        state: ObGDState,
        params: PyTree | None = None,
        *,
        td_error: Array,
        trace_decay: Array,
        auxiliary_grads: PyTree | None = None,
        **kwargs,
    ) -> tuple[PyTree, ObGDState]:
        del params, kwargs
        lr = learning_rate(state.count) if callable(learning_rate) else learning_rate
        count = optax.safe_increment(state.count)
        eligibility_trace = jax.tree.map(
            lambda z, g: z + g, state.eligibility_trace, updates
        )

        trace_norm = optax.tree.norm(eligibility_trace, ord=1)
        overshoot_bound = lr * kappa * jnp.maximum(jnp.abs(td_error), 1.0) * trace_norm
        step_size = lr / jnp.maximum(1.0, overshoot_bound)

        if auxiliary_grads is None:
            updates = jax.tree.map(
                lambda z: (step_size * td_error * z).astype(z.dtype),
                eligibility_trace,
            )
        else:
            updates = jax.tree.map(
                lambda z, aux: (step_size * (td_error * z + aux)).astype(z.dtype),
                eligibility_trace,
                auxiliary_grads,
            )

        next_eligibility_trace = jax.tree.map(
            lambda z: trace_decay * z, eligibility_trace
        )
        return updates, ObGDState(count=count, eligibility_trace=next_eligibility_trace)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def adaptive_obgd(
    learning_rate: optax.ScalarOrSchedule = 1.0,
    kappa: float = 2.0,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> optax.GradientTransformationExtraArgs:
    def init_fn(params: PyTree) -> AdaptiveObGDState:
        return AdaptiveObGDState(
            count=jnp.zeros((), jnp.int32),
            eligibility_trace=optax.tree.zeros_like(params),
            nu=optax.tree.zeros_like(params),
        )

    def update_fn(
        updates: PyTree,
        state: AdaptiveObGDState,
        params: PyTree | None = None,
        *,
        td_error: Array,
        trace_decay: Array,
        auxiliary_grads: PyTree | None = None,
        **kwargs,
    ) -> tuple[PyTree, AdaptiveObGDState]:
        del params, kwargs
        lr = learning_rate(state.count) if callable(learning_rate) else learning_rate
        count = optax.safe_increment(state.count)
        eligibility_trace = jax.tree.map(
            lambda z, g: z + g, state.eligibility_trace, updates
        )

        nu = jax.tree.map(
            lambda v, z: b2 * v + (1.0 - b2) * jnp.square(td_error * z),
            state.nu,
            eligibility_trace,
        )
        nu_hat = optax.tree.bias_correction(nu, b2, count)
        scale = jax.tree.map(lambda v: jax.lax.rsqrt(v + eps), nu_hat)

        trace_norm = sum(
            (
                jnp.sum(jnp.abs(z) * s)
                for z, s in zip(
                    jax.tree.leaves(eligibility_trace), jax.tree.leaves(scale)
                )
            ),
            jnp.array(0.0),
        )

        overshoot_bound = lr * kappa * jnp.maximum(jnp.abs(td_error), 1.0) * trace_norm
        step_size = lr / jnp.maximum(1.0, overshoot_bound)

        if auxiliary_grads is None:
            updates = jax.tree.map(
                lambda z, s: (step_size * td_error * z * s).astype(z.dtype),
                eligibility_trace,
                scale,
            )
        else:
            updates = jax.tree.map(
                lambda z, aux, s: (step_size * (td_error * z + aux) * s).astype(
                    z.dtype
                ),
                eligibility_trace,
                auxiliary_grads,
                scale,
            )

        next_eligibility_trace = jax.tree.map(
            lambda z: trace_decay * z, eligibility_trace
        )
        return updates, AdaptiveObGDState(
            count=count, eligibility_trace=next_eligibility_trace, nu=nu
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)
