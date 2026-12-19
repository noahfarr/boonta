from typing import Literal

import jax
import jax.numpy as jnp

from boonta.utils.typing import Array

from . import min_gru
from .scan import associative, pallas, sequential

IMPLEMENTATIONS = {
    "associative": associative,
    "pallas": pallas,
    "sequential": sequential,
}

MIN_GRU_IMPLEMENTATIONS = {
    "associative": min_gru.associative,
    "pallas": min_gru.pallas,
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


def get_min_gru_implementation(name: str | None = None):
    if name is None:
        return _min_gru if _accelerated() else min_gru.associative
    if name not in MIN_GRU_IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown minGRU implementation {name!r}, expected one of {sorted(MIN_GRU_IMPLEMENTATIONS)}."
        )
    return MIN_GRU_IMPLEMENTATIONS[name]


def _min_gru(mixed: Array, x: Array, done: Array, init: Array) -> tuple[Array, Array]:
    return jax.lax.platform_dependent(
        mixed, x, done, init, cpu=min_gru.associative, default=min_gru.pallas
    )


def _accelerated() -> bool:
    return jax.default_backend() == "gpu" and any(
        "nvidia" in device.device_kind.lower()
        and float(device.compute_capability) >= 9.0
        for device in jax.local_devices()
    )


__all__ = [
    "get_attention_implementation",
    "get_min_gru_implementation",
    "get_scan_implementation",
    "associative",
    "pallas",
    "sequential",
]
