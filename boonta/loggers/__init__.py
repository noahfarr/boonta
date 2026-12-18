from .file import FileLogger
from .logger import Logger, MultiLogger
from .orbax import OrbaxLogger

__all__ = [
    "ConsoleLogger",
    "DashboardLogger",
    "FileLogger",
    "HuggingFaceLogger",
    "Logger",
    "MultiLogger",
    "OrbaxLogger",
    "TensorboardLogger",
    "TrackioLogger",
    "WandbLogger",
]


def __getattr__(name):
    if name == "ConsoleLogger":
        from .console import ConsoleLogger

        return ConsoleLogger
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
