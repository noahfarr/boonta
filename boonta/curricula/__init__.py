from boonta.algorithms import Algorithm
from boonta.podracers.podracer import Pit
from boonta.utils.typing import Environment

from . import league, ler, neupl, per, plr, sgs
from .curriculum import Curriculum


def default(
    algorithm: Algorithm, environment: Environment, **kwargs
) -> tuple[Algorithm, Environment, Pit]:
    return algorithm, environment, Pit()


__all__ = [
    "Curriculum",
    "default",
    "league",
    "ler",
    "neupl",
    "per",
    "plr",
    "sgs",
]
