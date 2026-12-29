from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp

from . import delta_rule
from .scan import associative, pallas, sequential

IMPLEMENTATIONS = {
    "associative": associative,
    "pallas": pallas,
    "sequential": sequential,
}

DELTA_RULE_IMPLEMENTATIONS = {
    "chunkwise": delta_rule.chunkwise,
    "pallas": delta_rule.pallas,
    "sequential": delta_rule.sequential,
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
        if _accelerated():
            return lambda a, b, init: jax.lax.platform_dependent(
                a,
                b,
                init,
                cpu=lambda a, b, init: associative(a, b, init).astype(a.dtype),
                default=pallas,
            )
        return associative
    if name not in IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown scan implementation {name!r}, expected one of {sorted(IMPLEMENTATIONS)}."
        )
    return IMPLEMENTATIONS[name]


def get_delta_rule_implementation(name: str | None = None):
    if name is None:
        if _triton_accelerated():
            return lambda q, k, v, beta, log_alpha, done, init, chunk_size=64: (
                jax.lax.platform_dependent(
                    q,
                    k,
                    v,
                    beta,
                    log_alpha,
                    done,
                    init,
                    cpu=partial(delta_rule.chunkwise, chunk_size=chunk_size),
                    default=partial(delta_rule.pallas, chunk_size=chunk_size),
                )
            )
        return delta_rule.chunkwise
    if name not in DELTA_RULE_IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown delta_rule implementation {name!r}, "
            f"expected one of {sorted(DELTA_RULE_IMPLEMENTATIONS)}."
        )
    return DELTA_RULE_IMPLEMENTATIONS[name]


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
    "delta_rule",
    "pallas",
    "sequential",
]
