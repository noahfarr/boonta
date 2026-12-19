import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from boonta.utils.typing import Array

from . import scan

BLOCK = 128


def _activate(x: Array) -> Array:
    return jnp.where(x >= 0, x + 0.5, jax.nn.sigmoid(x))


def _forward(
    mixed: Array, x: Array, keep: Array, init: Array
) -> tuple[Array, Array, Array]:
    batch, steps, features = x.shape

    @functools.partial(
        plgpu.kernel,
        out_type=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(init.shape, x.dtype),
        ),
        grid=(batch, features // BLOCK),
        grid_names=("batch", "group"),
    )
    def kernel(mixed_ref, x_ref, keep_ref, init_ref, out_ref, before_ref, last_ref):
        row = jax.lax.axis_index("batch")
        start = jax.lax.axis_index("group") * BLOCK
        lanes = pl.ds(start, BLOCK)

        def body(t, state):
            candidate, update, highway = (
                mixed_ref[row, t, pl.ds(start + i * features, BLOCK)].astype(
                    jnp.float32
                )
                for i in range(3)
            )
            skip = x_ref[row, t, lanes].astype(jnp.float32)
            state = state * keep_ref[row, t]
            before_ref[row, t, lanes] = state.astype(before_ref.dtype)
            state += jax.nn.sigmoid(update) * (_activate(candidate) - state)
            out = skip + jax.nn.sigmoid(highway) * (state - skip)
            out_ref[row, t, lanes] = out.astype(out_ref.dtype)
            return state

        state = init_ref[row, lanes].astype(jnp.float32)
        state = jax.lax.fori_loop(0, steps, body, state)
        last_ref[row, lanes] = state.astype(last_ref.dtype)

    return kernel(mixed, x, keep, init)


def _backward(
    mixed: Array, x: Array, keep: Array, before: Array, dout: Array, dlast: Array
) -> tuple[Array, Array, Array]:
    batch, steps, features = x.shape

    @functools.partial(
        plgpu.kernel,
        out_type=(
            jax.ShapeDtypeStruct(mixed.shape, mixed.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(dlast.shape, dlast.dtype),
        ),
        grid=(batch, features // BLOCK),
        grid_names=("batch", "group"),
    )
    def kernel(
        mixed_ref,
        x_ref,
        keep_ref,
        before_ref,
        dout_ref,
        dlast_ref,
        dmixed_ref,
        dx_ref,
        dinit_ref,
    ):
        row = jax.lax.axis_index("batch")
        start = jax.lax.axis_index("group") * BLOCK
        lanes = pl.ds(start, BLOCK)

        def body(i, dstate):
            t = steps - 1 - i
            columns = [pl.ds(start + i * features, BLOCK) for i in range(3)]
            candidate, update, highway = (
                mixed_ref[row, t, column].astype(jnp.float32) for column in columns
            )
            skip = x_ref[row, t, lanes].astype(jnp.float32)
            before = before_ref[row, t, lanes].astype(jnp.float32)
            dout = dout_ref[row, t, lanes].astype(jnp.float32)

            update, highway = jax.nn.sigmoid(update), jax.nn.sigmoid(highway)
            value = _activate(candidate)
            state = before + update * (value - before)
            slope = jnp.where(candidate >= 0, 1.0, value * (1 - value))

            dstate = dstate + dout * highway
            gradients = (
                dstate * update * slope,
                dstate * (value - before) * update * (1 - update),
                dout * (state - skip) * highway * (1 - highway),
            )
            for column, gradient in zip(columns, gradients):
                dmixed_ref[row, t, column] = gradient.astype(dmixed_ref.dtype)
            dx_ref[row, t, lanes] = (dout * (1 - highway)).astype(dx_ref.dtype)
            return dstate * (1 - update) * keep_ref[row, t]

        dstate = dlast_ref[row, lanes].astype(jnp.float32)
        dstate = jax.lax.fori_loop(0, steps, body, dstate)
        dinit_ref[row, lanes] = dstate.astype(dinit_ref.dtype)

    return kernel(mixed, x, keep, before, dout, dlast)


@jax.custom_vjp
def _min_gru(mixed: Array, x: Array, keep: Array, init: Array) -> tuple[Array, Array]:
    out, _, last = _forward(mixed, x, keep, init)
    return last, out


def _min_gru_fwd(mixed, x, keep, init):
    out, before, last = _forward(mixed, x, keep, init)
    return (last, out), (mixed, x, keep, before)


def _min_gru_bwd(residual, cotangent):
    dlast, dout = cotangent
    dmixed, dx, dinit = _backward(*residual, dout, dlast)
    return dmixed, dx, None, dinit


_min_gru.defvjp(_min_gru_fwd, _min_gru_bwd)


def pallas(mixed: Array, x: Array, done: Array, init: Array) -> tuple[Array, Array]:
    *_, features = x.shape
    if features % BLOCK:
        return associative(mixed, x, done, init)
    keep = 1 - done.astype(jnp.float32)
    return _min_gru(mixed, x.astype(mixed.dtype), keep, init.astype(mixed.dtype))


def associative(
    mixed: Array, x: Array, done: Array, init: Array
) -> tuple[Array, Array]:
    candidate, update, highway = jnp.split(mixed.astype(jnp.float32), 3, axis=-1)
    update, highway = jax.nn.sigmoid(update), jax.nn.sigmoid(highway)
    keep = 1 - jnp.expand_dims(done, -1).astype(jnp.float32)
    states = scan.associative((1 - update) * keep, update * _activate(candidate), init)
    out = x + highway * (states - x)
    return states[:, -1].astype(mixed.dtype), out.astype(mixed.dtype)
