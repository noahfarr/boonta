"""Chunkwise and Pallas kernels for the gated delta rule.

Computes the per-head matrix-state recurrence with inline episode resets:

    S_{t-} = 0 if done_t else exp(log_alpha_t) * S_{t-1}
    S_t    = S_{t-} + beta_t * k_t (x) (v_t - S_{t-}^T k_t)
    y_t    = S_t^T q_t

Three implementations share the same signature:
- ``sequential``: exact ``jax.lax.scan`` reference (``O(T)`` depth).
- ``chunkwise``: WY-representation chunkwise parallel algorithm in XLA.
- ``pallas``: WY-representation with Pallas Triton kernels for the unit-lower
  triangular inverse and inter-chunk state scan (falling back to ``chunkwise``
  on CPU or unsupported shapes).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

from boonta.utils.typing import Array

MIN_PALLAS_TILE = 16
MAX_PALLAS_CHUNK = 64
MAX_PALLAS_HEAD_DIM = 128
# Keep the inter-chunk Pallas kernel within ~100 KB SMEM on consumer GPUs.
BLOCK_V_SMALL = 32
BLOCK_V_LARGE = 64


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _precision_for(dtype: jnp.dtype) -> jax.lax.Precision | None:
    return jax.lax.Precision.HIGHEST if dtype == jnp.float32 else None


def _dot_dtype_for(dtype: jnp.dtype) -> jnp.dtype:
    return jnp.bfloat16 if dtype == jnp.bfloat16 else jnp.float32


def _dot(a: Array, b: Array, trans_a: bool = False, trans_b: bool = False) -> Array:
    return pltriton.dot(a, b, trans_a=trans_a, trans_b=trans_b, allow_tf32=False)


def _validate_inputs(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk_size: int,
) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (batch, steps, heads, dim) tensors for q, k, v, "
            f"got {q.shape}, {k.shape}, {v.shape}."
        )
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape
    if k.shape != (batch, steps, heads, key_dim):
        raise ValueError(f"Expected k shape {q.shape}, got {k.shape}.")
    if v.shape[:3] != (batch, steps, heads):
        raise ValueError(
            f"Expected v leading shape {(batch, steps, heads)}, got {v.shape[:3]}."
        )
    if beta.shape != (batch, steps, heads):
        raise ValueError(
            f"Expected beta shape {(batch, steps, heads)}, got {beta.shape}."
        )
    if log_alpha.shape != (batch, steps, heads):
        raise ValueError(
            f"Expected log_alpha shape {(batch, steps, heads)}, got {log_alpha.shape}."
        )
    if done.shape != (batch, steps):
        raise ValueError(f"Expected done shape {(batch, steps)}, got {done.shape}.")
    if init.shape != (batch, heads, key_dim, value_dim):
        raise ValueError(
            f"Expected init shape {(batch, heads, key_dim, value_dim)}, "
            f"got {init.shape}."
        )
    if chunk_size < 1:
        raise ValueError(f"Expected chunk_size >= 1, got {chunk_size}.")


def _step(
    state: Array,
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    precision: jax.lax.Precision | None,
) -> tuple[Array, Array]:
    reset = done.astype(bool)[:, None]
    safe_log_alpha = jnp.where(reset, 0.0, log_alpha.astype(jnp.float32))
    alpha = jnp.where(reset, 0.0, jnp.exp(safe_log_alpha))
    state = alpha[:, :, None, None] * state

    q32 = q.astype(jnp.float32)
    k32 = k.astype(jnp.float32)
    v32 = v.astype(jnp.float32)
    pred = jnp.einsum("bhk,bhkv->bhv", k32, state, precision=precision)
    delta = beta.astype(jnp.float32)[:, :, None] * (v32 - pred)
    state = state + jnp.einsum("bhk,bhv->bhkv", k32, delta, precision=precision)
    out = jnp.einsum("bhk,bhkv->bhv", q32, state, precision=precision)
    return state, out.astype(q.dtype)


def _chunk_decay(log_alpha: Array, done: Array) -> tuple[Array, Array, Array, Array]:
    """Compute intra-chunk and boundary decay factors respecting ``done`` resets."""
    *_, chunk = log_alpha.shape
    reset = done.astype(bool)
    safe_log_alpha = jnp.where(reset, 0.0, log_alpha)
    segment = jnp.cumsum(reset.astype(jnp.int32), axis=-1)
    cumulative = jnp.cumsum(safe_log_alpha, axis=-1)

    causal = jnp.tril(jnp.ones((chunk, chunk), dtype=bool))
    same_segment = (segment[..., :, None] == segment[..., None, :]) & causal
    diff = jnp.where(
        same_segment, cumulative[..., :, None] - cumulative[..., None, :], 0.0
    )
    decay = jnp.where(same_segment, jnp.exp(diff), 0.0)

    no_reset = segment == 0
    carry_decay = jnp.where(
        no_reset, jnp.exp(jnp.where(no_reset, cumulative, 0.0)), 0.0
    )

    last_segment = segment[..., -1:]
    last_cumulative = cumulative[..., -1:]
    survives = segment == last_segment
    end_decay = jnp.where(
        survives,
        jnp.exp(jnp.where(survives, last_cumulative - cumulative, 0.0)),
        0.0,
    )

    chunk_no_reset = segment[..., -1] == 0
    total_decay = jnp.where(
        chunk_no_reset,
        jnp.exp(jnp.where(chunk_no_reset, cumulative[..., -1], 0.0)),
        0.0,
    )
    return decay, carry_decay, end_decay, total_decay


def _inv_unit_lower_pallas(lower: Array) -> Array:
    """Invert ``I + lower`` where ``lower`` is strictly lower-triangular."""
    orig_shape = lower.shape
    *_, size = orig_shape
    flat = lower.reshape(-1, size, size).astype(jnp.float32)
    batch, *_ = flat.shape

    def kernel(lower_ref, inv_ref):
        rows = jnp.arange(MIN_PALLAS_TILE)
        cols = jnp.arange(MIN_PALLAS_TILE)
        eye = (rows[:, None] == cols[None, :]).astype(jnp.float32)
        zeros = jnp.zeros((MIN_PALLAS_TILE, MIN_PALLAS_TILE), jnp.float32)

        def invert_diag_tile(offset: int) -> Array:
            def body(i, acc):
                row_l = lower_ref[offset + i, pl.ds(offset, MIN_PALLAS_TILE)]
                contrib = jnp.sum(
                    jnp.where((rows < i)[:, None], row_l[:, None] * acc, 0.0), axis=0
                )
                new_row = jnp.where(cols < i, -contrib, jnp.where(cols == i, 1.0, 0.0))
                return jnp.where(rows[:, None] == i, new_row[None, :], acc)

            return jax.lax.fori_loop(1, MIN_PALLAS_TILE, body, eye)

        num_tiles = size // MIN_PALLAS_TILE
        tiles = [[zeros] * num_tiles for _ in range(num_tiles)]
        for i in range(num_tiles):
            tiles[i][i] = invert_diag_tile(i * MIN_PALLAS_TILE)
            for j in range(i):
                acc = zeros
                for k in range(j, i):
                    tile_ik = lower_ref[
                        pl.ds(i * MIN_PALLAS_TILE, MIN_PALLAS_TILE),
                        pl.ds(k * MIN_PALLAS_TILE, MIN_PALLAS_TILE),
                    ]
                    acc = acc + _dot(tile_ik, tiles[k][j])
                tiles[i][j] = -_dot(tiles[i][i], acc)

        for i in range(num_tiles):
            for j in range(num_tiles):
                inv_ref[
                    pl.ds(i * MIN_PALLAS_TILE, MIN_PALLAS_TILE),
                    pl.ds(j * MIN_PALLAS_TILE, MIN_PALLAS_TILE),
                ] = tiles[i][j]

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, size, size), jnp.float32),
        grid=(batch,),
        in_specs=[pl.BlockSpec((None, size, size), lambda i: (i, 0, 0))],
        out_specs=pl.BlockSpec((None, size, size), lambda i: (i, 0, 0)),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=1),
    )(flat)
    return out.reshape(orig_shape)


@jax.custom_vjp
def _solve_unit_lower_pallas(lower: Array, rhs: Array) -> Array:
    inv = _inv_unit_lower_pallas(lower)
    return jnp.einsum(
        "...ij,...jk->...ik", inv, rhs, precision=jax.lax.Precision.HIGHEST
    )


def _solve_unit_lower_fwd(lower: Array, rhs: Array):
    inv = _inv_unit_lower_pallas(lower)
    out = jnp.einsum(
        "...ij,...jk->...ik", inv, rhs, precision=jax.lax.Precision.HIGHEST
    )
    return out, (inv, out)


def _solve_unit_lower_bwd(res, d_out: Array):
    inv, out = res
    *_, size = inv.shape
    strict = jnp.tril(jnp.ones((size, size), dtype=bool), k=-1)
    d_rhs = jnp.einsum(
        "...ji,...jk->...ik", inv, d_out, precision=jax.lax.Precision.HIGHEST
    )
    d_lower = -jnp.einsum(
        "...ik,...jk->...ij", d_rhs, out, precision=jax.lax.Precision.HIGHEST
    )
    return jnp.where(strict, d_lower, 0.0), d_rhs


_solve_unit_lower_pallas.defvjp(_solve_unit_lower_fwd, _solve_unit_lower_bwd)


def _solve_unit_lower(lower: Array, rhs: Array, use_pallas: bool) -> Array:
    *_, size = lower.shape
    if (
        use_pallas
        and jax.default_backend() == "gpu"
        and MIN_PALLAS_TILE <= size <= MAX_PALLAS_CHUNK
        and size % MIN_PALLAS_TILE == 0
    ):
        return _solve_unit_lower_pallas(lower, rhs)
    matrix = jnp.eye(size, dtype=jnp.float32) + lower
    return jax.lax.linalg.triangular_solve(
        matrix, rhs, left_side=True, lower=True, unit_diagonal=True
    )


def _pad_and_chunk(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    chunk: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape
    pad = (-steps) % chunk
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        log_alpha = jnp.pad(log_alpha, ((0, 0), (0, pad), (0, 0)))
        done = jnp.pad(done, ((0, 0), (0, pad)), constant_values=False)

    num_chunks = (steps + pad) // chunk
    return (
        jnp.moveaxis(q, 1, 2).reshape(batch, heads, num_chunks, chunk, key_dim),
        jnp.moveaxis(k, 1, 2).reshape(batch, heads, num_chunks, chunk, key_dim),
        jnp.moveaxis(v, 1, 2).reshape(batch, heads, num_chunks, chunk, value_dim),
        jnp.moveaxis(beta, 1, 2).reshape(batch, heads, num_chunks, chunk),
        jnp.moveaxis(log_alpha, 1, 2).reshape(batch, heads, num_chunks, chunk),
        done.reshape(batch, 1, num_chunks, chunk),
    )


def _prepare_chunks(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    chunk: int,
    use_pallas_tril: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute WY chunk representations ``(u, w)`` and decay factors."""
    q, k, v, beta, log_alpha, done = _pad_and_chunk(
        q, k, v, beta, log_alpha, done, chunk
    )
    dot_dtype = _dot_dtype_for(q.dtype)
    precision = _precision_for(q.dtype)
    q32 = q.astype(jnp.float32)
    k32 = k.astype(jnp.float32)
    v32 = v.astype(jnp.float32)
    k_dot = k.astype(dot_dtype)

    decay, carry_decay, end_decay, total_decay = _chunk_decay(
        log_alpha.astype(jnp.float32), done
    )
    strict_causal = jnp.tril(jnp.ones((chunk, chunk), dtype=bool), k=-1)
    *_, value_dim = v32.shape

    beta32 = beta.astype(jnp.float32)
    kk = jnp.einsum(
        "bhnck,bhnjk->bhncj",
        k_dot,
        k_dot,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    lower = beta32[..., :, None] * jnp.where(strict_causal, decay * kk, 0.0)
    rhs_u = beta32[..., None] * v32
    rhs_w = (beta32 * carry_decay)[..., None] * k32

    solved = _solve_unit_lower(
        lower,
        jnp.concatenate([rhs_u, rhs_w], axis=-1),
        use_pallas=use_pallas_tril,
    )
    u = solved[..., :value_dim]
    w = solved[..., value_dim:]
    k_decayed = k32 * end_decay[..., None]
    return q32, k32, u, w, k_decayed, decay, carry_decay, total_decay


def _scan_chunks_xla(
    w: Array,
    u: Array,
    k_decayed: Array,
    total_decay: Array,
    init: Array,
    precision: jax.lax.Precision | None,
) -> tuple[Array, Array, Array]:
    _, num_chunks, *_ = w.shape
    if num_chunks == 1:
        v_new = u[:, 0] - jnp.einsum("bck,bkv->bcv", w[:, 0], init, precision=precision)
        h_final = total_decay[:, 0, None, None] * init + jnp.einsum(
            "bck,bcv->bkv", k_decayed[:, 0], v_new, precision=precision
        )
        return init[:, None], v_new[:, None], h_final

    def step(h, xs):
        wc, uc, kc, dc = xs
        v_new = uc - jnp.einsum("bck,bkv->bcv", wc, h, precision=precision)
        h_next = dc[:, None, None] * h + jnp.einsum(
            "bck,bcv->bkv", kc, v_new, precision=precision
        )
        return h_next, (h, v_new)

    h_final, (states, v_new) = jax.lax.scan(
        step,
        init,
        (
            jnp.moveaxis(w, 1, 0),
            jnp.moveaxis(u, 1, 0),
            jnp.moveaxis(k_decayed, 1, 0),
            jnp.moveaxis(total_decay, 1, 0),
        ),
    )
    return jnp.moveaxis(states, 0, 1), jnp.moveaxis(v_new, 0, 1), h_final


def _scan_chunks_pallas_fwd(
    w: Array,
    u: Array,
    k_decayed: Array,
    total_decay: Array,
    init: Array,
) -> tuple[Array, Array, Array]:
    batch_heads, num_chunks, chunk, key_dim = w.shape
    *_, value_dim = u.shape
    block_v = min(value_dim, BLOCK_V_SMALL if key_dim > 64 else BLOCK_V_LARGE)
    num_v = value_dim // block_v
    dot_dtype = w.dtype

    def kernel(w_ref, u_ref, k_ref, d_ref, init_ref, states_ref, vnew_ref, final_ref):
        h = init_ref[...].astype(jnp.float32)

        def body(c, h):
            states_ref[c] = h.astype(states_ref.dtype)
            wc = w_ref[c]
            uc = u_ref[c].astype(jnp.float32)
            kc = k_ref[c]
            dc = d_ref[c].astype(jnp.float32)
            v_new = uc - _dot(wc, h.astype(dot_dtype))
            vnew_ref[c] = v_new.astype(vnew_ref.dtype)
            return dc * h + _dot(kc, v_new.astype(dot_dtype), trans_a=True)

        h_final = jax.lax.fori_loop(0, num_chunks, body, h)
        final_ref[...] = h_final.astype(final_ref.dtype)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(
                (batch_heads, num_chunks, key_dim, value_dim), init.dtype
            ),
            jax.ShapeDtypeStruct((batch_heads, num_chunks, chunk, value_dim), u.dtype),
            jax.ShapeDtypeStruct((batch_heads, key_dim, value_dim), init.dtype),
        ),
        grid=(batch_heads, num_v),
        in_specs=[
            pl.BlockSpec((None, num_chunks, chunk, key_dim), lambda i, j: (i, 0, 0, 0)),
            pl.BlockSpec((None, num_chunks, chunk, block_v), lambda i, j: (i, 0, 0, j)),
            pl.BlockSpec((None, num_chunks, chunk, key_dim), lambda i, j: (i, 0, 0, 0)),
            pl.BlockSpec((None, num_chunks), lambda i, j: (i, 0)),
            pl.BlockSpec((None, key_dim, block_v), lambda i, j: (i, 0, j)),
        ],
        out_specs=(
            pl.BlockSpec(
                (None, num_chunks, key_dim, block_v), lambda i, j: (i, 0, 0, j)
            ),
            pl.BlockSpec((None, num_chunks, chunk, block_v), lambda i, j: (i, 0, 0, j)),
            pl.BlockSpec((None, key_dim, block_v), lambda i, j: (i, 0, j)),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(w, u, k_decayed, total_decay, init)


def _scan_chunks_pallas_bwd(
    w: Array,
    k_decayed: Array,
    total_decay: Array,
    states: Array,
    v_new: Array,
    d_states: Array,
    d_vnew: Array,
    d_final: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    batch_heads, num_chunks, chunk, key_dim = w.shape
    *_, value_dim = v_new.shape
    block_v = min(value_dim, BLOCK_V_SMALL if key_dim > 64 else BLOCK_V_LARGE)
    num_v = value_dim // block_v
    dot_dtype = w.dtype

    def kernel(
        w_ref,
        k_ref,
        d_ref,
        states_ref,
        vnew_ref,
        dstates_ref,
        dvnew_ref,
        dfinal_ref,
        dw_ref,
        du_ref,
        dk_ref,
        dd_ref,
        dinit_ref,
    ):
        dh = dfinal_ref[...].astype(jnp.float32)

        def body(step_idx, dh):
            c = num_chunks - 1 - step_idx
            hc = states_ref[c].astype(jnp.float32)
            vnew_c = vnew_ref[c].astype(dot_dtype)
            wc = w_ref[c]
            kc = k_ref[c]
            dc = d_ref[c].astype(jnp.float32)
            dh_dot = dh.astype(dot_dtype)

            dd_ref[c] = jnp.sum(dh * hc)
            dk_ref[c] = _dot(vnew_c, dh_dot, trans_b=True)
            dv = dvnew_ref[c].astype(jnp.float32) + _dot(kc, dh_dot)
            du_ref[c] = dv.astype(du_ref.dtype)
            dv_dot = dv.astype(dot_dtype)
            dw_ref[c] = -_dot(dv_dot, hc.astype(dot_dtype), trans_b=True)
            return (
                dstates_ref[c].astype(jnp.float32)
                + dc * dh
                - _dot(wc, dv_dot, trans_a=True)
            )

        dh0 = jax.lax.fori_loop(0, num_chunks, body, dh)
        dinit_ref[...] = dh0.astype(dinit_ref.dtype)

    dw_parts, du, dk_parts, dd_parts, dinit = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(
                (num_v, batch_heads, num_chunks, chunk, key_dim), jnp.float32
            ),
            jax.ShapeDtypeStruct(
                (batch_heads, num_chunks, chunk, value_dim), v_new.dtype
            ),
            jax.ShapeDtypeStruct(
                (num_v, batch_heads, num_chunks, chunk, key_dim), jnp.float32
            ),
            jax.ShapeDtypeStruct((num_v, batch_heads, num_chunks), jnp.float32),
            jax.ShapeDtypeStruct((batch_heads, key_dim, value_dim), states.dtype),
        ),
        grid=(batch_heads, num_v),
        in_specs=[
            pl.BlockSpec((None, num_chunks, chunk, key_dim), lambda i, j: (i, 0, 0, 0)),
            pl.BlockSpec((None, num_chunks, chunk, key_dim), lambda i, j: (i, 0, 0, 0)),
            pl.BlockSpec((None, num_chunks), lambda i, j: (i, 0)),
            pl.BlockSpec(
                (None, num_chunks, key_dim, block_v), lambda i, j: (i, 0, 0, j)
            ),
            pl.BlockSpec((None, num_chunks, chunk, block_v), lambda i, j: (i, 0, 0, j)),
            pl.BlockSpec(
                (None, num_chunks, key_dim, block_v), lambda i, j: (i, 0, 0, j)
            ),
            pl.BlockSpec((None, num_chunks, chunk, block_v), lambda i, j: (i, 0, 0, j)),
            pl.BlockSpec((None, key_dim, block_v), lambda i, j: (i, 0, j)),
        ],
        out_specs=(
            pl.BlockSpec(
                (None, None, num_chunks, chunk, key_dim), lambda i, j: (j, i, 0, 0, 0)
            ),
            pl.BlockSpec((None, num_chunks, chunk, block_v), lambda i, j: (i, 0, 0, j)),
            pl.BlockSpec(
                (None, None, num_chunks, chunk, key_dim), lambda i, j: (j, i, 0, 0, 0)
            ),
            pl.BlockSpec((None, None, num_chunks), lambda i, j: (j, i, 0)),
            pl.BlockSpec((None, key_dim, block_v), lambda i, j: (i, 0, j)),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=1),
    )(w, k_decayed, total_decay, states, v_new, d_states, d_vnew, d_final)
    dw = (dw_parts[0] if num_v == 1 else jnp.sum(dw_parts, axis=0)).astype(w.dtype)
    dk = (dk_parts[0] if num_v == 1 else jnp.sum(dk_parts, axis=0)).astype(
        k_decayed.dtype
    )
    dd = (dd_parts[0] if num_v == 1 else jnp.sum(dd_parts, axis=0)).astype(
        total_decay.dtype
    )
    return dw, du, dk, dd, dinit


@jax.custom_vjp
def _scan_chunks_pallas(
    w: Array, u: Array, k_decayed: Array, total_decay: Array, init: Array
) -> tuple[Array, Array, Array]:
    return _scan_chunks_pallas_fwd(w, u, k_decayed, total_decay, init)


def _scan_chunks_fwd(w, u, k_decayed, total_decay, init):
    states, v_new, h_final = _scan_chunks_pallas_fwd(w, u, k_decayed, total_decay, init)
    return (states, v_new, h_final), (w, k_decayed, total_decay, states, v_new)


def _scan_chunks_bwd(res, cotangents):
    w, k_decayed, total_decay, states, v_new = res
    d_states, d_vnew, d_final = cotangents
    return _scan_chunks_pallas_bwd(
        w, k_decayed, total_decay, states, v_new, d_states, d_vnew, d_final
    )


_scan_chunks_pallas.defvjp(_scan_chunks_fwd, _scan_chunks_bwd)


def _readout_chunks(
    q32: Array,
    k32: Array,
    states: Array,
    v_new: Array,
    decay: Array,
    carry_decay: Array,
    steps: int,
    out_dtype: jnp.dtype,
) -> Array:
    batch, heads, num_chunks, chunk, _ = q32.shape
    *_, value_dim = v_new.shape
    dot_dtype = _dot_dtype_for(out_dtype)
    precision = _precision_for(out_dtype)

    attn = (
        jnp.einsum(
            "bhnck,bhnjk->bhncj",
            q32.astype(dot_dtype),
            k32.astype(dot_dtype),
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        * decay
    )
    out = jnp.einsum(
        "bhnck,bhnkv->bhncv",
        (q32 * carry_decay[..., None]).astype(dot_dtype),
        states.astype(dot_dtype),
        precision=precision,
        preferred_element_type=jnp.float32,
    ) + jnp.einsum(
        "bhncj,bhnjv->bhncv",
        attn.astype(dot_dtype),
        v_new.astype(dot_dtype),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    out = out.reshape(batch, heads, num_chunks * chunk, value_dim)[:, :, :steps]
    return jnp.moveaxis(out, 1, 2).astype(out_dtype)


def _run_chunked(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk: int,
    use_pallas: bool,
) -> tuple[Array, Array]:
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape

    q32, k32, u, w, k_decayed, decay, carry_decay, total_decay = _prepare_chunks(
        q, k, v, beta, log_alpha, done, chunk, use_pallas_tril=use_pallas
    )
    _, _, num_chunks, *_ = q32.shape
    batch_heads = batch * heads
    init32 = init.astype(jnp.float32).reshape(batch_heads, key_dim, value_dim)

    if use_pallas:
        dot_dtype = _dot_dtype_for(q.dtype)
        states, v_new, h_final = _scan_chunks_pallas(
            w.reshape(batch_heads, num_chunks, chunk, key_dim).astype(dot_dtype),
            u.reshape(batch_heads, num_chunks, chunk, value_dim).astype(dot_dtype),
            k_decayed.reshape(batch_heads, num_chunks, chunk, key_dim).astype(
                dot_dtype
            ),
            total_decay.reshape(batch_heads, num_chunks),
            init32,
        )
    else:
        states, v_new, h_final = _scan_chunks_xla(
            w.reshape(batch_heads, num_chunks, chunk, key_dim),
            u.reshape(batch_heads, num_chunks, chunk, value_dim),
            k_decayed.reshape(batch_heads, num_chunks, chunk, key_dim),
            total_decay.reshape(batch_heads, num_chunks),
            init32,
            precision=_precision_for(q.dtype),
        )

    states = states.reshape(batch, heads, num_chunks, key_dim, value_dim)
    v_new = v_new.reshape(batch, heads, num_chunks, chunk, value_dim)
    h_final = h_final.reshape(batch, heads, key_dim, value_dim).astype(init.dtype)
    out = _readout_chunks(q32, k32, states, v_new, decay, carry_decay, steps, q.dtype)
    return h_final, out


def sequential(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
) -> tuple[Array, Array]:
    """Sequential ``jax.lax.scan`` reference for the gated delta rule.

    Args:
        q: Queries of shape ``(batch, steps, heads, key_dim)``.
        k: Keys of shape ``(batch, steps, heads, key_dim)``.
        v: Values of shape ``(batch, steps, heads, value_dim)``.
        beta: Update step sizes of shape ``(batch, steps, heads)``.
        log_alpha: Log decay factors of shape ``(batch, steps, heads)``.
        done: Boolean episode-start flags of shape ``(batch, steps)``.
        init: Initial state of shape ``(batch, heads, key_dim, value_dim)``.
        chunk_size: Unused; accepted for signature parity with ``chunkwise``/``pallas``.

    Returns:
        ``(final_state, outputs)`` with shapes ``init.shape`` and ``v.shape`` (in ``q.dtype``).
    """
    _validate_inputs(q, k, v, beta, log_alpha, done, init, chunk_size)
    _, steps, *_ = q.shape
    precision = _precision_for(q.dtype)
    if steps == 1:
        state, out = _step(
            init.astype(jnp.float32),
            q[:, 0],
            k[:, 0],
            v[:, 0],
            beta[:, 0],
            log_alpha[:, 0],
            done[:, 0],
            precision,
        )
        return state.astype(init.dtype), out[:, None]

    def body(state, xs):
        return _step(state, *xs, precision)

    inputs = (
        jnp.moveaxis(q, 1, 0),
        jnp.moveaxis(k, 1, 0),
        jnp.moveaxis(v, 1, 0),
        jnp.moveaxis(beta, 1, 0),
        jnp.moveaxis(log_alpha, 1, 0),
        jnp.moveaxis(done, 1, 0),
    )
    final_state, outputs = jax.lax.scan(body, init.astype(jnp.float32), inputs)
    return final_state.astype(init.dtype), jnp.moveaxis(outputs, 0, 1)


def chunkwise(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
) -> tuple[Array, Array]:
    """WY-chunkwise XLA implementation of the gated delta rule.

    See ``sequential`` for argument shapes and semantics.
    """
    _validate_inputs(q, k, v, beta, log_alpha, done, init, chunk_size)
    _, steps, *_ = q.shape
    if steps == 1:
        return sequential(q, k, v, beta, log_alpha, done, init, chunk_size=chunk_size)
    return _run_chunked(
        q, k, v, beta, log_alpha, done, init, min(chunk_size, steps), use_pallas=False
    )


def pallas(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
) -> tuple[Array, Array]:
    """WY-chunkwise Pallas Triton implementation of the gated delta rule.

    Falls back to ``chunkwise`` on non-GPU backends or shapes outside the
    power-of-two Pallas tile constraints (``16 <= key_dim, value_dim <= 128``
    and ``chunk_size >= 16``). See ``sequential`` for argument shapes and semantics.
    """
    _validate_inputs(q, k, v, beta, log_alpha, done, init, chunk_size)
    _, steps, _, key_dim = q.shape
    *_, value_dim = v.shape
    if steps == 1:
        return sequential(q, k, v, beta, log_alpha, done, init, chunk_size=chunk_size)

    chunk = chunk_size
    if (
        jax.default_backend() != "gpu"
        or steps < MIN_PALLAS_TILE
        or not _is_power_of_two(chunk)
        or chunk < MIN_PALLAS_TILE
        or not _is_power_of_two(key_dim)
        or not (MIN_PALLAS_TILE <= key_dim <= MAX_PALLAS_HEAD_DIM)
        or not _is_power_of_two(value_dim)
        or not (MIN_PALLAS_TILE <= value_dim <= MAX_PALLAS_HEAD_DIM)
    ):
        return chunkwise(q, k, v, beta, log_alpha, done, init, chunk_size=chunk_size)

    while chunk > MIN_PALLAS_TILE and chunk >= 2 * steps:
        chunk //= 2

    return _run_chunked(q, k, v, beta, log_alpha, done, init, chunk, use_pallas=True)
