from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from boonta.utils.typing import Array, PyTree


class ObGDState(NamedTuple):
    trace: PyTree
    second_moment: PyTree
    count: Array


def obgd(
    learning_rate: float = 1.0,
    kappa: float = 2.0,
    adaptive: bool = False,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> optax.GradientTransformationExtraArgs:
    def init(params: PyTree) -> ObGDState:
        return ObGDState(
            trace=jax.tree.map(jnp.zeros_like, params),
            second_moment=jax.tree.map(jnp.zeros_like, params) if adaptive else (),
            count=jnp.zeros((), jnp.int32),
        )

    def update(
        grads: PyTree,
        state: ObGDState,
        params: PyTree | None = None,
        *,
        delta: Array,
        decay: Array,
        direct: PyTree | None = None,
        **kwargs,
    ) -> tuple[PyTree, ObGDState]:
        count = state.count + 1
        trace = jax.tree.map(lambda z, g: decay * z + g, state.trace, grads)
        second_moment = state.second_moment
        scale = jax.tree.map(jnp.ones_like, trace)
        if adaptive:
            second_moment = jax.tree.map(
                lambda v, z: b2 * v + (1.0 - b2) * jnp.square(delta * z),
                state.second_moment,
                trace,
            )
            scale = jax.tree.map(
                lambda v: jax.lax.rsqrt(v / (1.0 - b2**count) + eps), second_moment
            )
        trace_norm = sum(
            jnp.sum(jnp.abs(z) * s)
            for z, s in zip(jax.tree.leaves(trace), jax.tree.leaves(scale))
        )
        overshoot = jnp.maximum(jnp.abs(delta), 1.0) * trace_norm
        step_size = learning_rate / jnp.maximum(1.0, learning_rate * kappa * overshoot)
        if direct is None:
            direct = jax.tree.map(jnp.zeros_like, trace)
        updates = jax.tree.map(
            lambda z, d, s: (step_size * (delta * z + d) * s).astype(z.dtype),
            trace,
            direct,
            scale,
        )
        return updates, ObGDState(trace, second_moment, count)

    return optax.GradientTransformationExtraArgs(init, update)
