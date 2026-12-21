import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

from boonta.utils.typing import Array


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _precision_for(dtype):
    return jax.lax.Precision.HIGHEST if dtype == jnp.float32 else None


def _dot_dtype_for(dtype):
    return jnp.bfloat16 if dtype == jnp.bfloat16 else jnp.float32


def chunk_decay(
    log_alpha: Array, done: Array
) -> tuple[Array, Array, Array, Array]:
    *_, chunk = log_alpha.shape
    done = done.astype(bool)
    safe_log_alpha = jnp.where(done, 0.0, log_alpha)
    segment = jnp.cumsum(done.astype(jnp.int32), axis=-1)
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


def _inv_tril_pallas(lower: Array) -> Array:
    orig_shape = lower.shape
    *_, size = orig_shape
    flat = lower.reshape(-1, size, size).astype(jnp.float32)
    batch, *_ = flat.shape

    def kernel(l_ref, a_ref):
        rows16 = jnp.arange(16)
        cols16 = jnp.arange(16)
        eye16 = (rows16[:, None] == cols16[None, :]).astype(jnp.float32)

        def inv16(off):
            def body(i, acc):
                row_l = l_ref[off + i, pl.ds(off, 16)]
                row_mask = rows16 < i
                contrib = jnp.sum(
                    jnp.where(row_mask[:, None], row_l[:, None] * acc, 0.0), axis=0
                )
                new_row = jnp.where(
                    cols16 < i, -contrib, jnp.where(cols16 == i, 1.0, 0.0)
                )
                return jnp.where(rows16[:, None] == i, new_row[None, :], acc)

            return jax.lax.fori_loop(1, 16, body, eye16)

        def dot16(x, y):
            return pltriton.dot(x, y, allow_tf32=False)

        a00 = inv16(0)
        if size == 16:
            a_ref[0:16, 0:16] = a00
            return

        a11 = inv16(16)
        m10 = l_ref[16:32, 0:16]
        a10 = -dot16(dot16(a11, m10), a00)
        zeros16 = jnp.zeros((16, 16), jnp.float32)
        a_ref[0:16, 0:16] = a00
        a_ref[0:16, 16:32] = zeros16
        a_ref[16:32, 0:16] = a10
        a_ref[16:32, 16:32] = a11
        if size == 32:
            return

        a22 = inv16(32)
        a33 = inv16(48)
        m20 = l_ref[32:48, 0:16]
        m21 = l_ref[32:48, 16:32]
        m30 = l_ref[48:64, 0:16]
        m31 = l_ref[48:64, 16:32]
        m32 = l_ref[48:64, 32:48]

        a32 = -dot16(dot16(a33, m32), a22)
        b20 = dot16(a22, m20)
        b21 = dot16(a22, m21)
        b30 = dot16(a32, m20) + dot16(a33, m30)
        b31 = dot16(a32, m21) + dot16(a33, m31)

        a20 = -(dot16(b20, a00) + dot16(b21, a10))
        a21 = -dot16(b21, a11)
        a30 = -(dot16(b30, a00) + dot16(b31, a10))
        a31 = -dot16(b31, a11)

        a_ref[0:16, 32:48] = zeros16
        a_ref[0:16, 48:64] = zeros16
        a_ref[16:32, 32:48] = zeros16
        a_ref[16:32, 48:64] = zeros16
        a_ref[32:48, 0:16] = a20
        a_ref[32:48, 16:32] = a21
        a_ref[32:48, 32:48] = a22
        a_ref[32:48, 48:64] = zeros16
        a_ref[48:64, 0:16] = a30
        a_ref[48:64, 16:32] = a31
        a_ref[48:64, 32:48] = a32
        a_ref[48:64, 48:64] = a33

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
def _solve_tril_pallas(lower: Array, rhs: Array) -> Array:
    inv = _inv_tril_pallas(lower)
    return jnp.einsum(
        "...ij,...jk->...ik", inv, rhs, precision=jax.lax.Precision.HIGHEST
    )


def _solve_tril_fwd(lower: Array, rhs: Array):
    inv = _inv_tril_pallas(lower)
    out = jnp.einsum(
        "...ij,...jk->...ik", inv, rhs, precision=jax.lax.Precision.HIGHEST
    )
    return out, (inv, out)


def _solve_tril_bwd(res, d_out: Array):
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


_solve_tril_pallas.defvjp(_solve_tril_fwd, _solve_tril_bwd)


def _solve_unit_lower(lower: Array, rhs: Array, use_pallas: bool) -> Array:
    *_, size = lower.shape
    if use_pallas and jax.default_backend() == "gpu" and size in (16, 32, 64):
        return _solve_tril_pallas(lower, rhs)
    matrix = jnp.eye(size, dtype=jnp.float32) + lower
    return jax.lax.linalg.triangular_solve(
        matrix,
        rhs,
        left_side=True,
        lower=True,
        unit_diagonal=True,
    )


def _step_one(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
) -> tuple[Array, Array]:
    done0 = done[:, 0].astype(bool)
    log_a0 = jnp.where(done0[:, None], 0.0, log_alpha[:, 0].astype(jnp.float32))
    alpha0 = jnp.where(done0[:, None], 0.0, jnp.exp(log_a0))
    state = alpha0[:, :, None, None] * init.astype(jnp.float32)
    precision = _precision_for(q.dtype)
    k0 = k[:, 0].astype(jnp.float32)
    v0 = v[:, 0].astype(jnp.float32)
    q0 = q[:, 0].astype(jnp.float32)
    pred = jnp.einsum("bhk,bhkv->bhv", k0, state, precision=precision)
    b0 = beta[:, 0].astype(jnp.float32)
    delta = b0[:, :, None] * (v0 - pred)
    state = state + jnp.einsum("bhk,bhv->bhkv", k0, delta, precision=precision)
    out = jnp.einsum("bhk,bhkv->bhv", q0, state, precision=precision)[:, None]
    return state.astype(init.dtype), out.astype(q.dtype)


def recurrent(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
) -> tuple[Array, Array]:
    _, steps, *_ = q.shape
    if steps == 1:
        return _step_one(q, k, v, beta, log_alpha, done, init)

    precision = _precision_for(q.dtype)

    def step(state, xs):
        qt, kt, vt, bt, log_at, donet = xs
        donet = donet.astype(bool)[:, None]
        safe_log_at = jnp.where(donet, 0.0, log_at.astype(jnp.float32))
        at = jnp.where(donet, 0.0, jnp.exp(safe_log_at))
        state = at[:, :, None, None] * state
        kt = kt.astype(jnp.float32)
        vt = vt.astype(jnp.float32)
        qt = qt.astype(jnp.float32)
        pred = jnp.einsum("bhk,bhkv->bhv", kt, state, precision=precision)
        delta = bt.astype(jnp.float32)[:, :, None] * (vt - pred)
        state = state + jnp.einsum("bhk,bhv->bhkv", kt, delta, precision=precision)
        out = jnp.einsum("bhk,bhkv->bhv", qt, state, precision=precision)
        return state, out.astype(q.dtype)

    inputs = (
        jnp.moveaxis(q, 1, 0),
        jnp.moveaxis(k, 1, 0),
        jnp.moveaxis(v, 1, 0),
        jnp.moveaxis(beta, 1, 0),
        jnp.moveaxis(log_alpha, 1, 0),
        jnp.moveaxis(done, 1, 0),
    )

    final_state, outputs = jax.lax.scan(step, init.astype(jnp.float32), inputs)
    return final_state.astype(init.dtype), jnp.moveaxis(outputs, 0, 1)


def _pad_and_chunk(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    chunk: int,
):
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape
    remainder = steps % chunk
    pad = (chunk - remainder) % chunk
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        log_alpha = jnp.pad(log_alpha, ((0, 0), (0, pad), (0, 0)))
        done = jnp.pad(done, ((0, 0), (0, pad)), constant_values=False)

    num_chunks = (steps + pad) // chunk
    q_c = jnp.moveaxis(q, 1, 2).reshape(batch, heads, num_chunks, chunk, key_dim)
    k_c = jnp.moveaxis(k, 1, 2).reshape(batch, heads, num_chunks, chunk, key_dim)
    v_c = jnp.moveaxis(v, 1, 2).reshape(batch, heads, num_chunks, chunk, value_dim)
    beta_c = jnp.moveaxis(beta, 1, 2).reshape(batch, heads, num_chunks, chunk)
    log_a_c = jnp.moveaxis(log_alpha, 1, 2).reshape(batch, heads, num_chunks, chunk)
    done_c = done.reshape(batch, 1, num_chunks, chunk)
    return q_c, k_c, v_c, beta_c, log_a_c, done_c


def _prepare_chunks(
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    log_alpha: Array,
    done: Array,
    chunk: int,
    use_pallas_tril: bool = False,
):
    q_c, k_c, v_c, beta_c, log_a_c, done_c = _pad_and_chunk(
        q, k, v, beta, log_alpha, done, chunk
    )
    dot_dtype = _dot_dtype_for(q.dtype)
    precision = _precision_for(q.dtype)
    q_f = q_c.astype(jnp.float32)
    k_f = k_c.astype(jnp.float32)
    v_f = v_c.astype(jnp.float32)
    k_d = k_c.astype(dot_dtype)
    log_a_f = log_a_c.astype(jnp.float32)

    decay, carry_decay, end_decay, total_decay = chunk_decay(log_a_f, done_c)
    strict_causal = jnp.tril(jnp.ones((chunk, chunk), dtype=bool), k=-1)
    *_, value_dim = v_f.shape

    beta_f = beta_c.astype(jnp.float32)
    kk = jnp.einsum(
        "bhnck,bhnjk->bhncj",
        k_d,
        k_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    lower = beta_f[..., :, None] * jnp.where(strict_causal, decay * kk, 0.0)
    rhs_u = beta_f[..., None] * v_f
    rhs_w = (beta_f * carry_decay)[..., None] * k_f

    solved = _solve_unit_lower(
        lower,
        jnp.concatenate([rhs_u, rhs_w], axis=-1),
        use_pallas=use_pallas_tril,
    )
    u_c = solved[..., :value_dim]
    w_c = solved[..., value_dim:]
    k_dec = k_f * end_decay[..., None]
    return q_f, k_f, u_c, w_c, k_dec, decay, carry_decay, total_decay


def _stage_b_xla(
    w: Array,
    u: Array,
    k_dec: Array,
    total_decay: Array,
    init: Array,
    precision=None,
) -> tuple[Array, Array, Array]:
    _, num_chunks, *_ = w.shape
    if num_chunks == 1:
        v_new = u[:, 0] - jnp.einsum("bck,bkv->bcv", w[:, 0], init, precision=precision)
        h_final = total_decay[:, 0, None, None] * init + jnp.einsum(
            "bck,bcv->bkv", k_dec[:, 0], v_new, precision=precision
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
            jnp.moveaxis(k_dec, 1, 0),
            jnp.moveaxis(total_decay, 1, 0),
        ),
    )
    return jnp.moveaxis(states, 0, 1), jnp.moveaxis(v_new, 0, 1), h_final


def _dot(a: Array, b: Array, trans_a: bool = False, trans_b: bool = False) -> Array:
    return pltriton.dot(a, b, trans_a=trans_a, trans_b=trans_b, allow_tf32=False)


def _stage_b_pallas_fwd(
    w: Array,
    u: Array,
    k_dec: Array,
    total_decay: Array,
    init: Array,
) -> tuple[Array, Array, Array]:
    batch_heads, num_chunks, chunk, key_dim = w.shape
    *_, value_dim = u.shape
    block_v = min(value_dim, 32)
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
    )(w, u, k_dec, total_decay, init)


def _stage_b_pallas_bwd(
    w: Array,
    k_dec: Array,
    total_decay: Array,
    states: Array,
    v_new: Array,
    d_states: Array,
    d_vnew: Array,
    d_final: Array,
):
    batch_heads, num_chunks, chunk, key_dim = w.shape
    *_, value_dim = v_new.shape
    block_v = min(value_dim, 32)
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
            dh_d = dh.astype(dot_dtype)

            dd_ref[c] = jnp.sum(dh * hc)
            dk_ref[c] = _dot(vnew_c, dh_d, trans_b=True)
            dv = dvnew_ref[c].astype(jnp.float32) + _dot(kc, dh_d)
            du_ref[c] = dv.astype(du_ref.dtype)
            dv_d = dv.astype(dot_dtype)
            dw_ref[c] = -_dot(dv_d, hc.astype(dot_dtype), trans_b=True)
            return dstates_ref[c].astype(jnp.float32) + dc * dh - _dot(
                wc, dv_d, trans_a=True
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
    )(w, k_dec, total_decay, states, v_new, d_states, d_vnew, d_final)
    dw = jnp.sum(dw_parts, axis=0).astype(w.dtype)
    dk = jnp.sum(dk_parts, axis=0).astype(k_dec.dtype)
    dd = jnp.sum(dd_parts, axis=0).astype(total_decay.dtype)
    return dw, du, dk, dd, dinit


@jax.custom_vjp
def _stage_b_pallas(
    w: Array, u: Array, k_dec: Array, total_decay: Array, init: Array
) -> tuple[Array, Array, Array]:
    return _stage_b_pallas_fwd(w, u, k_dec, total_decay, init)


def _stage_b_fwd(w, u, k_dec, total_decay, init):
    states, v_new, h_final = _stage_b_pallas_fwd(w, u, k_dec, total_decay, init)
    return (states, v_new, h_final), (w, k_dec, total_decay, states, v_new)


def _stage_b_bwd(res, cotangents):
    w, k_dec, total_decay, states, v_new = res
    d_states, d_vnew, d_final = cotangents
    return _stage_b_pallas_bwd(
        w, k_dec, total_decay, states, v_new, d_states, d_vnew, d_final
    )


_stage_b_pallas.defvjp(_stage_b_fwd, _stage_b_bwd)


def _finish_chunks(
    q_f: Array,
    k_f: Array,
    states: Array,
    v_new: Array,
    decay: Array,
    carry_decay: Array,
    steps: int,
    out_dtype,
) -> Array:
    batch, heads, num_chunks, chunk, _ = q_f.shape
    *_, value_dim = v_new.shape
    dot_dtype = _dot_dtype_for(out_dtype)
    precision = _precision_for(out_dtype)
    q_d = q_f.astype(dot_dtype)
    k_d = k_f.astype(dot_dtype)
    states_d = states.astype(dot_dtype)
    vnew_d = v_new.astype(dot_dtype)

    attn = (
        jnp.einsum(
            "bhnck,bhnjk->bhncj",
            q_d,
            k_d,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        * decay
    )
    out = jnp.einsum(
        "bhnck,bhnkv->bhncv",
        (q_f * carry_decay[..., None]).astype(dot_dtype),
        states_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    ) + jnp.einsum(
        "bhncj,bhnjv->bhncv",
        attn.astype(dot_dtype),
        vnew_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    out = out.reshape(batch, heads, num_chunks * chunk, value_dim)[:, :, :steps]
    return jnp.moveaxis(out, 1, 2).astype(out_dtype)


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
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape
    if steps == 1:
        return _step_one(q, k, v, beta, log_alpha, done, init)

    chunk = min(chunk_size, steps)
    q_f, k_f, u_c, w_c, k_dec, decay, carry_decay, total_decay = _prepare_chunks(
        q, k, v, beta, log_alpha, done, chunk, use_pallas_tril=False
    )
    _, _, num_chunks, *_ = q_f.shape
    batch_heads = batch * heads
    states, v_new, h_final = _stage_b_xla(
        w_c.reshape(batch_heads, num_chunks, chunk, key_dim),
        u_c.reshape(batch_heads, num_chunks, chunk, value_dim),
        k_dec.reshape(batch_heads, num_chunks, chunk, key_dim),
        total_decay.reshape(batch_heads, num_chunks),
        init.astype(jnp.float32).reshape(batch_heads, key_dim, value_dim),
        precision=_precision_for(q.dtype),
    )
    states = states.reshape(batch, heads, num_chunks, key_dim, value_dim)
    v_new = v_new.reshape(batch, heads, num_chunks, chunk, value_dim)
    h_final = h_final.reshape(batch, heads, key_dim, value_dim).astype(init.dtype)
    out = _finish_chunks(
        q_f, k_f, states, v_new, decay, carry_decay, steps, q.dtype
    )
    return h_final, out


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
    batch, steps, heads, key_dim = q.shape
    *_, value_dim = v.shape
    if steps == 1:
        return _step_one(q, k, v, beta, log_alpha, done, init)

    chunk = chunk_size
    if (
        jax.default_backend() != "gpu"
        or steps < 16
        or not _is_power_of_two(chunk)
        or chunk < 16
        or not _is_power_of_two(key_dim)
        or key_dim < 16
        or not _is_power_of_two(value_dim)
        or value_dim < 16
        or key_dim > 128
        or value_dim > 128
    ):
        return chunkwise(
            q, k, v, beta, log_alpha, done, init, chunk_size=chunk_size
        )

    while chunk > 16 and chunk >= 2 * steps:
        chunk //= 2

    q_f, k_f, u_c, w_c, k_dec, decay, carry_decay, total_decay = _prepare_chunks(
        q, k, v, beta, log_alpha, done, chunk, use_pallas_tril=True
    )
    _, _, num_chunks, *_ = q_f.shape
    batch_heads = batch * heads
    dot_dtype = _dot_dtype_for(q.dtype)
    states, v_new, h_final = _stage_b_pallas(
        w_c.reshape(batch_heads, num_chunks, chunk, key_dim).astype(dot_dtype),
        u_c.reshape(batch_heads, num_chunks, chunk, value_dim).astype(dot_dtype),
        k_dec.reshape(batch_heads, num_chunks, chunk, key_dim).astype(dot_dtype),
        total_decay.reshape(batch_heads, num_chunks),
        init.astype(jnp.float32).reshape(batch_heads, key_dim, value_dim),
    )
    states = states.reshape(batch, heads, num_chunks, key_dim, value_dim)
    v_new = v_new.reshape(batch, heads, num_chunks, chunk, value_dim)
    h_final = h_final.reshape(batch, heads, key_dim, value_dim).astype(init.dtype)
    out = _finish_chunks(
        q_f, k_f, states, v_new, decay, carry_decay, steps, q.dtype
    )
    return h_final, out
