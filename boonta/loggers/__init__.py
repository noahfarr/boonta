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
    "TensorboardLogger",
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
    if name == "TensorboardLogger":
        from .tensorboard import TensorboardLogger

        return TensorboardLogger
    if name == "TrackioLogger":
        from .trackio import TrackioLogger

        return TrackioLogger
    if name == "WandbLogger":
        from .wandb import WandbLogger

        return WandbLogger
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
