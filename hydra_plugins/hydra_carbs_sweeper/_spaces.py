import math

import attr
from carbs import LinearSpace, LogitSpace, LogSpace, RealNumberSpace

from .config import Distribution


@attr.s(auto_attribs=True, hash=True)
class Pow2Space(RealNumberSpace):
    min: float = 1.0
    max: float = float("+inf")
    is_integer: bool = True

    def basic_from_param(self, value):
        return math.log2(value) / self.scale

    def param_from_basic(self, value, is_rounded: bool = True):
        value = value * self.scale
        if is_rounded:
            value = round(value / self.rounding_factor) * self.rounding_factor
        return 2**value

    def round_tensor_in_basic(self, value):
        import torch

        return (
            torch.round(value * self.scale / self.rounding_factor)
            * self.rounding_factor
            / self.scale
        )

    @property
    def plot_scale(self) -> str:
        return "log"


def space(entry):
    name = (
        entry.distribution.name
        if isinstance(entry.distribution, Distribution)
        else str(entry.distribution)
    )
    bounds = dict(min=float(entry.min), max=float(entry.max))
    rounding = dict(rounding_factor=entry.rounding_factor)

    if name == "uniform":
        return LinearSpace(**bounds, scale=scale(entry, entry.max - entry.min))
    if name == "int_uniform":
        return LinearSpace(
            **bounds,
            scale=max(scale(entry, entry.max - entry.min), 3.0),
            is_integer=True,
            **rounding,
        )
    if name == "uniform_pow2":
        width = math.log2(entry.max) - math.log2(entry.min)
        return Pow2Space(**bounds, scale=scale(entry, width), **rounding)
    if name == "log_normal":
        width = math.log10(entry.max) - math.log10(entry.min)
        return LogSpace(**bounds, scale=scale(entry, width))
    if name == "logit_normal":
        width = _logit(entry.max) - _logit(entry.min)
        return LogitSpace(**bounds, scale=scale(entry, width))
    raise ValueError(f"Unknown distribution {name!r}.")


def scale(entry, width: float) -> float:
    if entry.scale is not None:
        return float(entry.scale)
    return max(width / 4.0, 1e-6)


def center(entry) -> float:
    low, high = float(entry.min), float(entry.max)
    if entry.center is not None:
        return min(max(float(entry.center), low), high)

    name = (
        entry.distribution.name
        if isinstance(entry.distribution, Distribution)
        else str(entry.distribution)
    )
    if name in ("log_normal", "uniform_pow2"):
        return math.sqrt(low * high)
    if name == "logit_normal":
        middle = (_logit(low) + _logit(high)) / 2.0
        return 1.0 / (1.0 + 10.0**-middle)
    return (low + high) / 2.0


def _logit(value: float) -> float:
    return math.log10(value / (1.0 - value))
