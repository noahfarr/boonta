from boonta.algorithms import Algorithm
from boonta.utils.typing import Environment

from boonta.podracers.podracer import Lap, Pit

from . import plr, psr, psro, usr
from .curriculum import Curriculum


def default(
    algorithm: Algorithm, environment: Environment, **kwargs
) -> tuple[Algorithm, Environment, Pit, Lap]:
    return algorithm, environment, Pit(), Lap()


__all__ = [
    "Curriculum",
    "default",
    "plr",
    "psr",
    "psro",
    "usr",
]
