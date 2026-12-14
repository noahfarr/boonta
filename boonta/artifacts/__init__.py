from .artifact import Artifact, Metrics, Text
from .checkpoint import Checkpoint
from .transcript import Transcript
from .video import Video

__all__ = [
    "Artifact",
    "Checkpoint",
    "Metrics",
    "Text",
    "Transcript",
    "TrueSkill",
    "Video",
]


def __getattr__(name):
    if name == "TrueSkill":
        from .trueskill import TrueSkill

        return TrueSkill
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
