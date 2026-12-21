import math

import flax.linen as nn
import jax
import jax.numpy as jnp

from boonta.utils.typing import Array, Carry, Dtype, Key

from ..kernels import get_delta_rule_implementation
from .block import Block


def _l2_normalize(x: Array, eps: float) -> Array:
    x_f = x.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f / norm).astype(x.dtype)


def _init_a_log(key: Key, shape: tuple[int, ...], dtype: Dtype = jnp.float32) -> Array:
    return jnp.log(jax.random.uniform(key, shape, dtype, minval=1.0, maxval=16.0))


def _init_dt_bias(
    key: Key,
    shape: tuple[int, ...],
    dtype: Dtype = jnp.float32,
    dt_min: float = 0.001,
    dt_max: float = 0.1,
) -> Array:
    dt = jnp.exp(
        jax.random.uniform(key, shape, dtype) * (math.log(dt_max) - math.log(dt_min))
        + math.log(dt_min)
    )
    return dt + jnp.log(-jnp.expm1(-dt))


class DeltaNet(Block):
    features: int
    num_heads: int = 4
    head_dim: int | None = None
    chunk_size: int = 64
    implementation: str | None = None
    use_bias: bool = False
    allow_negative_eigenvalues: bool = False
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
        self.projections = nn.DenseGeneral(
            features=(3, self.num_heads, head_dim),
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.beta = nn.Dense(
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

    def project(
        self, x: Array | dict[str, Array]
    ) -> tuple[Array, Array, Array, Array, Array]:
        if isinstance(x, dict):
            x = jnp.concatenate([x["obs"], x["action"]], axis=-1)
        qkv = nn.silu(self.projections(x))
        q = _l2_normalize(qkv[..., 0, :, :], self.eps)
        k = _l2_normalize(qkv[..., 1, :, :], self.eps)
        v = qkv[..., 2, :, :]
        beta = nn.sigmoid(self.beta(x).astype(jnp.float32))
        if self.allow_negative_eigenvalues:
            beta = 2.0 * beta
        return q, k, v, beta, jnp.zeros_like(beta)

    def __call__(
        self, carry: Carry, inputs: Array | dict[str, Array], done: Array
    ) -> tuple[Array, Array]:
        obs = inputs["obs"] if isinstance(inputs, dict) else inputs
        batch_size, _, *features = obs.shape
        if carry is None:
            carry = self.initialize_carry(jax.random.key(0), (batch_size, *features))
        q, k, v, beta, log_alpha = nn.remat(lambda module, x: module.project(x))(
            self, inputs
        )
        delta_rule = get_delta_rule_implementation(self.implementation)
        self.sow("intermediates", "gain", beta)
        carry, readout = delta_rule(
            q, k, v, beta, log_alpha, done, carry, chunk_size=self.chunk_size
        )
        self.sow("intermediates", "readout", readout)
        return carry, self.output_projection(self.norm(readout))

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Array:
        *batch_size, _ = input_shape
        head_dim = self.head_dim or self.features // self.num_heads
        return jnp.zeros(
            (*batch_size, self.num_heads, head_dim, head_dim), dtype=jnp.float32
        )


class GatedDeltaNet(Block):
    features: int
    num_heads: int = 4
    head_dim: int | None = None
    chunk_size: int = 64
    implementation: str | None = None
    use_bias: bool = False
    allow_negative_eigenvalues: bool = False
    isolate_control: bool = False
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
        self.projections = nn.DenseGeneral(
            features=(4, self.num_heads, head_dim),
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.beta = nn.Dense(
            self.num_heads,
            use_bias=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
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
        self.norm = nn.RMSNorm(dtype=self.dtype, param_dtype=self.param_dtype)
        self.output_projection = nn.DenseGeneral(
            self.features,
            axis=(-2, -1),
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.out_kernel_init or self.kernel_init,
        )

    def project(
        self, x: Array | dict[str, Array]
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        if isinstance(x, dict):
            if self.isolate_control:
                obs_x, ctrl_x = x["obs"], x["action"]
            else:
                obs_x = ctrl_x = jnp.concatenate([x["obs"], x["action"]], axis=-1)
        else:
            obs_x = ctrl_x = x
        qkvg = self.projections(obs_x)
        q = _l2_normalize(nn.silu(qkvg[..., 0, :, :]), self.eps)
        k = _l2_normalize(nn.silu(qkvg[..., 1, :, :]), self.eps)
        v = nn.silu(qkvg[..., 2, :, :])
        gate = qkvg[..., 3, :, :]
        beta = nn.sigmoid(self.beta(obs_x).astype(jnp.float32))
        if self.allow_negative_eigenvalues:
            beta = 2.0 * beta
        log_alpha = -jnp.exp(self.a_log.astype(jnp.float32)) * nn.softplus(
            self.alpha(ctrl_x).astype(jnp.float32) + self.dt_bias.astype(jnp.float32)
        )
        return q, k, v, beta, log_alpha, gate

    def __call__(
        self, carry: Carry, inputs: Array | dict[str, Array], done: Array
    ) -> tuple[Array, Array]:
        obs = inputs["obs"] if isinstance(inputs, dict) else inputs
        batch_size, _, *features = obs.shape
        if carry is None:
            carry = self.initialize_carry(jax.random.key(0), (batch_size, *features))
        q, k, v, beta, log_alpha, gate = nn.remat(lambda module, x: module.project(x))(
            self, inputs
        )
        delta_rule = get_delta_rule_implementation(self.implementation)
        self.sow("intermediates", "gain", beta)
        self.sow("intermediates", "retention", jnp.exp(log_alpha))
        self.sow("intermediates", "output_gate", nn.silu(gate))
        carry, readout = delta_rule(
            q, k, v, beta, log_alpha, done, carry, chunk_size=self.chunk_size
        )
        self.sow("intermediates", "readout", readout)
        return carry, self.output_projection(self.norm(readout) * nn.silu(gate))

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Array:
        *batch_size, _ = input_shape
        head_dim = self.head_dim or self.features // self.num_heads
        return jnp.zeros(
            (*batch_size, self.num_heads, head_dim, head_dim), dtype=jnp.float32
        )
