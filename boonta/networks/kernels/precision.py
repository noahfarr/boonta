import jax
import jax.numpy as jnp

from boonta.utils.typing import Array

from .delta_rule import _precision_for, chunk_decay


def _step_one(
    q: Array,
    k: Array,
    inv_r: Array,
    log_lambda: Array,
    done: Array,
    init: Array,
) -> tuple[Array, Array, Array]:
    done0 = done[:, 0].astype(bool)
    log_l0 = jnp.where(done0[:, None], 0.0, log_lambda[:, 0].astype(jnp.float32))
    lam0 = jnp.where(done0[:, None], 0.0, jnp.exp(log_l0))
    prec = lam0[:, :, None, None] * init.astype(jnp.float32)
    k0 = k[:, 0].astype(jnp.float32)
    q0 = q[:, 0].astype(jnp.float32)
    inv_r0 = inv_r[:, 0].astype(jnp.float32)
    precision = _precision_for(q.dtype)
    rho_k = jnp.maximum(
        jnp.einsum("bhk,bhkl,bhl->bh", k0, prec, k0, precision=precision), 0.0
    )[:, None]
    prec = prec + jnp.einsum("bh,bhk,bhl->bhkl", inv_r0, k0, k0, precision=precision)
    rho_q = jnp.maximum(
        jnp.einsum("bhk,bhkl,bhl->bh", q0, prec, q0, precision=precision), 0.0
    )[:, None]
    return prec.astype(init.dtype), rho_k, rho_q


def recurrent(
    q: Array,
    k: Array,
    inv_r: Array,
    log_lambda: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
    scan_fn=None,
) -> tuple[Array, Array, Array]:
    _, steps, *_ = q.shape
    if steps == 1:
        return _step_one(q, k, inv_r, log_lambda, done, init)

    precision = _precision_for(q.dtype)

    def step(prec, xs):
        qt, kt, inv_rt, log_lt, donet = xs
        donet = donet.astype(bool)[:, None]
        safe_log_lt = jnp.where(donet, 0.0, log_lt.astype(jnp.float32))
        lt = jnp.where(donet, 0.0, jnp.exp(safe_log_lt))
        prec = lt[:, :, None, None] * prec
        kt = kt.astype(jnp.float32)
        qt = qt.astype(jnp.float32)
        inv_rt = inv_rt.astype(jnp.float32)
        rho_k = jnp.maximum(
            jnp.einsum("bhk,bhkl,bhl->bh", kt, prec, kt, precision=precision), 0.0
        )
        prec = prec + jnp.einsum(
            "bh,bhk,bhl->bhkl", inv_rt, kt, kt, precision=precision
        )
        rho_q = jnp.maximum(
            jnp.einsum("bhk,bhkl,bhl->bh", qt, prec, qt, precision=precision), 0.0
        )
        return prec, (rho_k, rho_q)

    inputs = (
        jnp.moveaxis(q, 1, 0),
        jnp.moveaxis(k, 1, 0),
        jnp.moveaxis(inv_r, 1, 0),
        jnp.moveaxis(log_lambda, 1, 0),
        jnp.moveaxis(done, 1, 0),
    )
    final_prec, (rho_k, rho_q) = jax.lax.scan(step, init.astype(jnp.float32), inputs)
    return (
        final_prec.astype(init.dtype),
        jnp.moveaxis(rho_k, 0, 1),
        jnp.moveaxis(rho_q, 0, 1),
    )


def chunkwise(
    q: Array,
    k: Array,
    inv_r: Array,
    log_lambda: Array,
    done: Array,
    init: Array,
    chunk_size: int = 64,
    scan_fn=None,
) -> tuple[Array, Array, Array]:
    batch, steps, heads, key_dim = q.shape
    if steps == 1:
        return _step_one(q, k, inv_r, log_lambda, done, init)

    chunk = min(chunk_size, steps)
    remainder = steps % chunk
    pad = (chunk - remainder) % chunk
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        inv_r = jnp.pad(inv_r, ((0, 0), (0, pad), (0, 0)))
        log_lambda = jnp.pad(log_lambda, ((0, 0), (0, pad), (0, 0)))
        done = jnp.pad(done, ((0, 0), (0, pad)), constant_values=False)

    num_chunks = (steps + pad) // chunk
    q_c = (
        jnp.moveaxis(q, 1, 2)
        .reshape(batch, heads, num_chunks, chunk, key_dim)
        .astype(jnp.float32)
    )
    k_c = (
        jnp.moveaxis(k, 1, 2)
        .reshape(batch, heads, num_chunks, chunk, key_dim)
        .astype(jnp.float32)
    )
    inv_r_c = (
        jnp.moveaxis(inv_r, 1, 2)
        .reshape(batch, heads, num_chunks, chunk)
        .astype(jnp.float32)
    )
    log_l_c = (
        jnp.moveaxis(log_lambda, 1, 2)
        .reshape(batch, heads, num_chunks, chunk)
        .astype(jnp.float32)
    )
    done_c = done.reshape(batch, 1, num_chunks, chunk)

    dot_dtype = jnp.bfloat16 if q.dtype == jnp.bfloat16 else jnp.float32
    q_d = q_c.astype(dot_dtype)
    k_d = k_c.astype(dot_dtype)
    precision = _precision_for(q.dtype)
    decay, carry_decay, end_decay, total_decay = chunk_decay(log_l_c, done_c)
    strict_causal = jnp.tril(jnp.ones((chunk, chunk), dtype=bool), k=-1)
    kk = jnp.einsum(
        "bhnck,bhnjk->bhncj",
        k_d,
        k_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    qk = jnp.einsum(
        "bhnck,bhnjk->bhncj",
        q_d,
        k_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    rho_k_intra = jnp.einsum(
        "bhncj,bhnj->bhnc",
        (kk * kk) * jnp.where(strict_causal, decay, 0.0),
        inv_r_c,
        precision=precision,
    )
    rho_q_intra = jnp.einsum(
        "bhncj,bhnj->bhnc", (qk * qk) * decay, inv_r_c, precision=precision
    )

    k_weighted = (k_c * (end_decay * inv_r_c)[..., None]).astype(dot_dtype)
    delta_prec = jnp.einsum(
        "bhnck,bhncl->bhnkl",
        k_weighted,
        k_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    init_f = init.astype(jnp.float32)

    if num_chunks == 1:
        prec_before = init_f[:, :, None]
        final_prec = total_decay[:, :, 0, None, None] * init_f + delta_prec[:, :, 0]
    else:
        batch_heads = batch * heads
        flat_size = key_dim * key_dim
        a_scan = jnp.broadcast_to(
            total_decay.reshape(batch_heads, num_chunks, 1),
            (batch_heads, num_chunks, flat_size),
        )
        b_scan = delta_prec.reshape(batch_heads, num_chunks, flat_size)
        init_flat = init_f.reshape(batch_heads, flat_size)
        prec_after = scan_fn(a_scan, b_scan, init_flat).reshape(
            batch, heads, num_chunks, key_dim, key_dim
        )
        prec_before = jnp.concatenate(
            [init_f[:, :, None], prec_after[:, :, :-1]], axis=2
        )
        final_prec = prec_after[:, :, -1]

    prec_d = prec_before.astype(dot_dtype)
    k_prec = jnp.einsum(
        "bhnck,bhnkl->bhncl",
        k_d,
        prec_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    q_prec = jnp.einsum(
        "bhnck,bhnkl->bhncl",
        q_d,
        prec_d,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    rho_k_carry = carry_decay * jnp.sum(k_prec * k_c, axis=-1)
    rho_q_carry = carry_decay * jnp.sum(q_prec * q_c, axis=-1)
    rho_k = jnp.maximum(rho_k_intra + rho_k_carry, 0.0).reshape(
        batch, heads, num_chunks * chunk
    )[:, :, :steps]
    rho_q = jnp.maximum(rho_q_intra + rho_q_carry, 0.0).reshape(
        batch, heads, num_chunks * chunk
    )[:, :, :steps]
    return (
        final_prec.astype(init.dtype),
        jnp.moveaxis(rho_k, 1, 2),
        jnp.moveaxis(rho_q, 1, 2),
    )
