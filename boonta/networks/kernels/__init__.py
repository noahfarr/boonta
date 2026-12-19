from typing import Literal

import jax
import jax.numpy as jnp

from boonta.utils.typing import Array

from .scan import associative, pallas, sequential

IMPLEMENTATIONS = {
    "associative": associative,
    "pallas": pallas,
    "sequential": sequential,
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
        return _dispatch if _accelerated() else associative
    if name not in IMPLEMENTATIONS:
        raise KeyError(
            f"Unknown scan implementation {name!r}, expected one of {sorted(IMPLEMENTATIONS)}."
        )
    return IMPLEMENTATIONS[name]


def _dispatch(a: Array, b: Array, init: Array) -> Array:
    return jax.lax.platform_dependent(
        a,
        b,
        init,
        cpu=lambda a, b, init: associative(a, b, init).astype(a.dtype),
        default=pallas,
    )


def _accelerated() -> bool:
    return jax.default_backend() == "gpu" and any(
        "nvidia" in device.device_kind.lower()
        and float(device.compute_capability) >= 9.0
        for device in jax.local_devices()
    )


__all__ = [
    "get_attention_implementation",
    "get_scan_implementation",
    "associative",
    "pallas",
    "sequential",
]
