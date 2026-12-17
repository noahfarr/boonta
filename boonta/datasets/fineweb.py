import jax
import numpy as np

from boonta import Timestep, Trajectory
from boonta.utils import Key


class FineWeb:
    size = None

    def __init__(self, dataset_id: str, length: int = 1024):
        self.tokens = np.memmap(dataset_id, dtype="<u2", mode="r")
        token_count, *_ = self.tokens.shape
        if token_count <= length:
            raise ValueError("The token file is shorter than one training window.")
        self.length = length

    def sample(self, key: Key, num_samples: int) -> Trajectory:
        token_count, *_ = self.tokens.shape
        generator = np.random.default_rng(np.asarray(jax.random.key_data(key)))
        starts = generator.integers(0, token_count - self.length, num_samples)
        tokens = np.stack(
            [self.tokens[start : start + self.length + 1] for start in starts], axis=1
        ).astype(np.int32)
        terminated = np.zeros_like(tokens, bool)
        terminated[0] = True
        return Trajectory(
            timesteps=Timestep(
                obs=tokens, terminated=terminated, truncated=np.zeros_like(tokens, bool)
            ),
            actions=tokens[1:],
            aux={},
        )

    def close(self) -> None:
        pass
