from .file import FileLogger
from .logger import Logger, MultiLogger
from .orbax import OrbaxLogger
from .xdg import XdgLogger

__all__ = [
    "DashboardLogger",
    "FileLogger",
    "HuggingFaceLogger",
    "Logger",
    "MultiLogger",
    "OrbaxLogger",
    "TrackioLogger",
    "WandbLogger",
    "XdgLogger",
]


def __getattr__(name):
    if name == "DashboardLogger":
        from .dashboard import DashboardLogger

        return DashboardLogger
    if name == "HuggingFaceLogger":
        from .huggingface import HuggingFaceLogger

        return HuggingFaceLogger
    if name == "TrackioLogger":
        from .trackio import TrackioLogger

        return TrackioLogger
    if name == "WandbLogger":
        from .wandb import WandbLogger

        return WandbLogger
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
