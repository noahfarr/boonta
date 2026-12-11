import math
from statistics import NormalDist

import attr
from carbs import LinearSpace, LogitSpace, LogSpace, RealNumberSpace

from .config import Distribution

SIGMAS_TO_BOUND = 3.0
MIN_IN_BOUNDS = 0.1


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


def distribution_name(entry) -> str:
    if isinstance(entry.distribution, Distribution):
        return entry.distribution.name
    return str(entry.distribution)


def position_on_axis(entry, value: float) -> float:
    name = distribution_name(entry)
    if name == "uniform_pow2":
        return math.log2(value)
    if name == "log_normal":
        return math.log10(value)
    if name == "logit_normal":
        return math.log10(value / (1 - value))
    return float(value)


def value_at_position(entry, position: float) -> float:
    name = distribution_name(entry)
    if name == "uniform_pow2":
        return 2**position
    if name == "log_normal":
        return 10**position
    if name == "logit_normal":
        return 1 / (1 + 10**-position)
    return position


def space(entry, radius: float):
    name = distribution_name(entry)
    bounds = dict(min=float(entry.min), max=float(entry.max), scale=scale(entry, radius))
    rounding = dict(rounding_factor=entry.rounding_factor)

    if name == "uniform":
        return LinearSpace(**bounds)
    if name == "int_uniform":
        return LinearSpace(**bounds, is_integer=True, **rounding)
    if name == "uniform_pow2":
        return Pow2Space(**bounds, **rounding)
    if name == "log_normal":
        return LogSpace(**bounds)
    if name == "logit_normal":
        return LogitSpace(**bounds)
    raise ValueError(f"unknown distribution {name!r}")


def scale(entry, radius: float) -> float:
    """The entry's scale, or the one that puts both bounds 3σ from the middle."""
    if entry.scale is not None:
        return float(entry.scale)
    width = position_on_axis(entry, entry.max) - position_on_axis(entry, entry.min)
    return max(width / (2 * SIGMAS_TO_BOUND * radius), 1e-6)


def center(entry) -> float:
    """The entry's center, or the middle of its range on its axis."""
    if entry.center is not None:
        return float(entry.center)
    middle = (position_on_axis(entry, entry.min) + position_on_axis(entry, entry.max)) / 2
    return value_at_position(entry, middle)


def unreached(params: dict, radius: float) -> list[str]:
    """Warnings about ranges the draws around each center will not cover."""
    warnings, in_bounds = [], 1.0
    for name, entry in params.items():
        sigma = radius * scale(entry, radius)
        middle = position_on_axis(entry, center(entry))
        low = position_on_axis(entry, entry.min)
        high = position_on_axis(entry, entry.max)
        for side, position in (("min", low), ("max", high)):
            if abs(position - middle) > SIGMAS_TO_BOUND * sigma:
                warnings.append(
                    f"{name}: {side} is {abs(position - middle) / sigma:.1f}σ from the center, "
                    "so draws rarely reach it; raise the scale or move the center"
                )
        draws = NormalDist(middle, sigma)
        in_bounds *= draws.cdf(high) - draws.cdf(low)
    if in_bounds < MIN_IN_BOUNDS:
        warnings.append(
            f"only {in_bounds:.1%} of draws land inside every bound, and CARBS throws the rest away"
        )
    return warnings
