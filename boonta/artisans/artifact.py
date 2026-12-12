from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Artifact:
    name: str
    data: Any


@dataclass(frozen=True)
class Text(Artifact):
    pass


@dataclass(frozen=True)
class Video(Artifact):
    fps: int = 16

    def encode(self, path) -> str:
        import av

        frames = np.asarray(self.data, dtype=np.uint8)
        if frames.ndim == 3:
            frames = np.repeat(frames[..., None], 3, axis=-1)
        _, height, width, _ = frames.shape
        frames = np.pad(
            frames[..., :3], ((0, 0), (0, height % 2), (0, width % 2), (0, 0)), mode="edge"
        )
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=max(self.fps, 1))
            stream.height, stream.width = frames.shape[1:3]
            stream.pix_fmt = "yuv420p"
            for frame in frames:
                container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            container.mux(stream.encode())
        return str(path)


@dataclass(frozen=True)
class Checkpoint(Artifact):
    score: float = float("-inf")


@dataclass(frozen=True)
class Metrics(Artifact):
    pass
