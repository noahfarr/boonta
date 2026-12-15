from boonta.algorithms import Algorithm
from boonta.podracers.podracer import Lap, Pit
from boonta.utils.typing import Environment

from . import league, neupl, plr, sgs
from .curriculum import Curriculum


def default(
    algorithm: Algorithm, environment: Environment, **kwargs
) -> tuple[Algorithm, Environment, Pit, Lap]:
    return algorithm, environment, Pit(), Lap()


__all__ = [
    "Curriculum",
    "default",
    "league",
    "neupl",
    "plr",
    "sgs",
]
