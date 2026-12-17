from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct

from boonta.utils.typing import Array, Dtype, Key

from ..kernels import (
    get_delta_rule_implementation,
    get_precision_implementation,
)
from .delta_net import _init_a_log, _init_dt_bias, _l2_normalize
from .linear_attention import LinearAttentionCellBase


@struct.dataclass
class AssociativeKalmanFilterCarry:
    state: Array
    precision: Array


def _rotate_with_cs(x: Array, cos: Array, sin: Array) -> Array:
    x_f = x.astype(jnp.float32)
    first, second = jnp.split(x_f, 2, axis=-1)
    rotated = jnp.concatenate(
        [first * cos - second * sin, second * cos + first * sin], axis=-1
    )
    return rotated.astype(x.dtype)


def _rotate_matrix(x: Array, cos: Array, sin: Array, axis: int) -> Array:
    cos = jnp.expand_dims(cos, axis=-1 if axis == -2 else -2)
    sin = jnp.expand_dims(sin, axis=-1 if axis == -2 else -2)
    first, second = jnp.split(x, 2, axis=axis)
    return jnp.concatenate(
        [first * cos - second * sin, second * cos + first * sin], axis=axis
    )


def _split_inputs(x: Array, control_dim: int) -> tuple[Array, Array]:
    if control_dim:
        return x[..., :-control_dim], x[..., -control_dim:]
    return x, x


def _innovation_nll(target: Array, pred: Array, innov_var: Array) -> Array:
    error = jax.lax.stop_gradient(target.astype(jnp.float32)) - pred.astype(jnp.float32)
    mse = jnp.mean(error * error, axis=-1)
    var = jnp.maximum(innov_var.astype(jnp.float32), 1e-2)
    weight = jax.lax.stop_gradient(jnp.sqrt(var))
    nll = weight * 0.5 * (mse / var + jnp.log(var))
    return jnp.mean(nll, axis=-1)


class AssociativeKalmanFilterCell(LinearAttentionCellBase):
    features: int
    num_heads: int = 4
    head_dim: int | None = None
    control_dim: int = 0
    use_bias: bool = False
    prior_precision: float = 1.0
    min_noise: float = 1e-3
    eps: float = 1e-6
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()
    out_kernel_init: nn.initializers.Initializer | None = None

    def setup(self):
        assert self.head_dim is not None or self.features % self.num_heads == 0, (
            f"Expected features ({self.features}) to be divisible by "
            f"num_heads ({self.num_heads})."
        )
        head_dim = self.head_dim or self.features // self.num_heads
        assert head_dim % 2 == 0, (
            f"Expected an even head_dim for orthogonal rotations, got {head_dim}."
        )
        half = head_dim // 2

        if self.control_dim == 0:
            self.projections = nn.DenseGeneral(
                features=(6, self.num_heads, head_dim),
                use_bias=self.use_bias,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
            )
        else:
            pair = partial(
                nn.DenseGeneral,
                features=(2, self.num_heads, head_dim),
                use_bias=self.use_bias,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
            )
            self.query_gate = pair()
            self.obs_kv = pair()
            self.predict_kv = pair()

        rotation = partial(
            nn.DenseGeneral,
            features=(self.num_heads, half),
            use_bias=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.zeros_init(),
        )
        self.key_rotation = rotation()
        self.value_rotation = rotation()

        self.predict_eta = nn.Dense(
            self.num_heads,
            use_bias=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            bias_init=nn.initializers.constant(-4.0),
        )
        self.alpha = nn.Dense(
            self.num_heads,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.a_log = self.param(
            "a_log", _init_a_log, (self.num_heads,), self.param_dtype
        )
        self.dt_bias = self.param(
            "dt_bias", _init_dt_bias, (self.num_heads,), self.param_dtype
        )
        self.precision_decay = nn.Dense(
            self.num_heads,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.precision_a_log = self.param(
            "precision_a_log", _init_a_log, (self.num_heads,), self.param_dtype
        )
        self.precision_dt_bias = self.param(
            "precision_dt_bias", _init_dt_bias, (self.num_heads,), self.param_dtype
        )
        self.obs_noise = nn.Dense(
            self.num_heads,
            use_bias=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.norm = nn.RMSNorm(dtype=self.dtype, param_dtype=self.param_dtype)
        self.output_projection = nn.DenseGeneral(
            self.features,
            axis=(-2, -1),
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.out_kernel_init or self.kernel_init,
        )
        self.uncertainty_projection = nn.Dense(
            self.features,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.zeros_init(),
        )

    def __call__(self, x: Array) -> tuple[Array, ...]:
        obs_x, ctrl_x = _split_inputs(x, self.control_dim)
        if self.control_dim == 0:
            proj = self.projections(x)
            q = _l2_normalize(nn.silu(proj[..., 0, :, :]), self.eps)
            k = _l2_normalize(nn.silu(proj[..., 1, :, :]), self.eps)
            v = nn.silu(proj[..., 2, :, :])
            b_k = _l2_normalize(nn.silu(proj[..., 3, :, :]), self.eps)
            b_v = nn.silu(proj[..., 4, :, :])
            gate = proj[..., 5, :, :]
        else:
            qg = self.query_gate(x)
            q = _l2_normalize(nn.silu(qg[..., 0, :, :]), self.eps)
            gate = qg[..., 1, :, :]
            kv = nn.silu(self.obs_kv(obs_x))
            k = _l2_normalize(kv[..., 0, :, :], self.eps)
            v = kv[..., 1, :, :]
            bkv = nn.silu(self.predict_kv(ctrl_x))
            b_k = _l2_normalize(bkv[..., 0, :, :], self.eps)
            b_v = bkv[..., 1, :, :]

        delta_theta = self.key_rotation(ctrl_x).astype(jnp.float32)
        delta_phi = self.value_rotation(ctrl_x).astype(jnp.float32)
        eta = 2.0 * nn.sigmoid(self.predict_eta(ctrl_x).astype(jnp.float32))
        log_alpha = -jnp.exp(self.a_log.astype(jnp.float32)) * nn.softplus(
            self.alpha(ctrl_x).astype(jnp.float32) + self.dt_bias.astype(jnp.float32)
        )
        log_lambda = -jnp.exp(self.precision_a_log.astype(jnp.float32)) * nn.softplus(
            self.precision_decay(ctrl_x).astype(jnp.float32)
            + self.precision_dt_bias.astype(jnp.float32)
        )
        noise = nn.softplus(self.obs_noise(obs_x).astype(jnp.float32)) + self.min_noise
        return (
            q,
            k,
            v,
            b_k,
            b_v,
            delta_theta,
            delta_phi,
            eta,
            log_alpha,
            log_lambda,
            noise,
            gate,
        )

    def attend(
        self,
        carry: AssociativeKalmanFilterCarry,
        inputs: tuple[Array, ...],
        done: Array,
        chunk_size: int = 64,
        implementation: str | None = None,
    ) -> tuple[AssociativeKalmanFilterCarry, tuple[Array, Array]]:
        (
            q,
            k,
            v,
            b_k,
            b_v,
            delta_theta,
            delta_phi,
            eta,
            log_alpha,
            log_lambda,
            noise,
            _,
        ) = inputs

        theta = jnp.cumsum(delta_theta, axis=1)
        phi = jnp.cumsum(delta_phi, axis=1)
        cos_t, sin_t = jnp.cos(theta), jnp.sin(theta)
        cos_p, sin_p = jnp.cos(phi), jnp.sin(phi)

        q_rot = _rotate_with_cs(q, cos_t, -sin_t)
        k_rot = _rotate_with_cs(k, cos_t, -sin_t)
        b_k_rot = _rotate_with_cs(b_k, cos_t, -sin_t)
        v_rot = _rotate_with_cs(v, cos_p, -sin_p)
        b_v_rot = _rotate_with_cs(b_v, cos_p, -sin_p)

        precision_impl = (
            implementation if implementation in ("chunkwise", "recurrent") else None
        )
        precision_fn = get_precision_implementation(precision_impl)
        prec_hat, rho_k, rho_q = precision_fn(
            q_rot,
            k_rot,
            1.0 / noise,
            log_lambda,
            done,
            carry.precision,
            chunk_size=chunk_size,
        )

        beta = 1.0 / (1.0 + noise * (self.prior_precision + rho_k))

        done_bool = done.astype(bool)
        eta_active = jnp.where(done_bool[:, :, None], 0.0, eta)
        add_v = (eta_active[..., None] * b_v_rot.astype(jnp.float32)).astype(
            v_rot.dtype
        )
        want_pred = self.is_mutable_collection("intermediates")

        delta_rule = get_delta_rule_implementation(implementation)
        state_hat, attended = delta_rule(
            q_rot,
            k_rot,
            v_rot,
            beta,
            log_alpha,
            done_bool,
            carry.state,
            chunk_size=chunk_size,
            add_k=b_k_rot,
            add_v=add_v,
            return_pred=want_pred,
        )

        if want_pred:
            out, pred = attended
            v_pred = _rotate_with_cs(pred, cos_p, sin_p)
            innov_var = 1.0 / (self.prior_precision + rho_k) + noise
            self.sow(
                "intermediates",
                "innovation",
                _innovation_nll(v, v_pred, innov_var),
                reduce_fn=lambda _, value: value,
            )
        else:
            out = attended

        mu = _rotate_with_cs(out, cos_p, sin_p)
        var_q = self.prior_precision / (self.prior_precision + rho_q)

        cos_t_last, sin_t_last = cos_t[:, -1], sin_t[:, -1]
        cos_p_last, sin_p_last = cos_p[:, -1], sin_p[:, -1]
        final_state = _rotate_matrix(
            _rotate_matrix(
                state_hat.astype(jnp.float32), cos_t_last, sin_t_last, axis=-2
            ),
            cos_p_last,
            sin_p_last,
            axis=-1,
        ).astype(carry.state.dtype)
        final_prec = _rotate_matrix(
            _rotate_matrix(
                prec_hat.astype(jnp.float32), cos_t_last, sin_t_last, axis=-2
            ),
            cos_t_last,
            sin_t_last,
            axis=-1,
        ).astype(carry.precision.dtype)
        return (
            AssociativeKalmanFilterCarry(state=final_state, precision=final_prec),
            (mu, var_q),
        )

    def output(
        self,
        attended: tuple[Array, Array],
        inputs: tuple[Array, ...],
        x: Array,
    ) -> Array:
        mu, var_q = attended
        *_, gate = inputs
        gated = self.norm(mu) * nn.silu(gate)
        return self.output_projection(gated) + self.uncertainty_projection(
            var_q.astype(gated.dtype)
        )

    @nn.nowrap
    def initialize_carry(
        self, key: Key, input_shape: tuple[int, ...]
    ) -> AssociativeKalmanFilterCarry:
        *batch_size, _ = input_shape
        head_dim = self.head_dim or self.features // self.num_heads
        zeros = jnp.zeros(
            (*batch_size, self.num_heads, head_dim, head_dim), dtype=jnp.float32
        )
        return AssociativeKalmanFilterCarry(state=zeros, precision=zeros)
