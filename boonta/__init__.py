__all__ = [
    "Timestep",
    "Trajectory",
]


def __getattr__(name):
    if name == "Timestep":
        from .timestep import Timestep

        return Timestep
    if name == "Trajectory":
        from .trajectory import Trajectory

        return Trajectory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
