from typing import Literal

import jax
import jax.numpy as jnp

from boonta.utils import broadcast
from boonta.utils.typing import Array, Carry

from . import delta_rule
from .rnn import reset_carry, rnn_scan
from .scan import associative, binary_operator, pallas, sequential

IMPLEMENTATIONS = {
    "associative": associative,
    "pallas": pallas,
    "sequential": sequential,
}

DELTA_RULE_IMPLEMENTATIONS = {
    "chunkwise": delta_rule.chunkwise,
    "pallas": delta_rule.pallas,
    "recurrent": delta_rule.recurrent,
}


def get_attention_implementation(
    head_dim, *lengths
) -> tuple[Literal["xla", "cudnn"], jnp.dtype]:
    capabilities = [
        float(device.compute_capability)
        for device in jax.local_devices()
        if device.platform == "gpu" and "nvidia" in device.device_kind.lower()
    ]
    if not capabilities:
        return "xla", jnp.float32
    capability = min(capabilities)
    limit = 256 if capability >= 9.0 else 128
    if (
        capability >= 8.0
        and head_dim % 8 == 0
        and head_dim <= limit
        and all(length % 2 == 0 for length in lengths)
    ):
        return "cudnn", jnp.bfloat16
    return "xla", jnp.float32


def get_scan_implementation(name: str | None = None):
    if name is None:
        return pallas if _accelerated() else associative
    if name not in IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown scan implementation {name!r}, expected one of {sorted(IMPLEMENTATIONS)}."
        )
    return IMPLEMENTATIONS[name]


def get_delta_rule_implementation(name: str | None = None):
    if name is None:
        return delta_rule.pallas if _triton_accelerated() else delta_rule.chunkwise
    if name not in DELTA_RULE_IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown delta_rule implementation {name!r}, "
            f"expected one of {sorted(DELTA_RULE_IMPLEMENTATIONS)}."
        )
    return DELTA_RULE_IMPLEMENTATIONS[name]


def linear_scan(
    a: Array,
    b: Array,
    carry: Carry,
    done: Array,
    initial_carry: Array,
    implementation: str | None = None,
) -> tuple[Array, Array]:
    if carry is None:
        carry = initial_carry
    scan_dtype = jnp.result_type(a, b)
    a, b = a.astype(scan_dtype), b.astype(scan_dtype)
    mask = broadcast(done, b)
    b = b + mask * a * jnp.expand_dims(initial_carry, 1).astype(scan_dtype)
    a = (1 - mask) * a
    scan = get_scan_implementation(implementation)
    carries = scan(a, b, carry.astype(scan_dtype))
    return jnp.take(carries, -1, axis=1).astype(carry.dtype), carries


def _accelerated() -> bool:
    return jax.default_backend() == "gpu" and any(
        "nvidia" in device.device_kind.lower()
        and float(device.compute_capability) >= 9.0
        for device in jax.local_devices()
    )


def _triton_accelerated() -> bool:
    return jax.default_backend() == "gpu" and any(
        "nvidia" in device.device_kind.lower()
        and float(device.compute_capability) >= 8.0
        for device in jax.local_devices()
    )


__all__ = [
    "get_attention_implementation",
    "get_delta_rule_implementation",
    "get_scan_implementation",
    "associative",
    "binary_operator",
    "delta_rule",
    "linear_scan",
    "pallas",
    "reset_carry",
    "rnn_scan",
    "sequential",
]
