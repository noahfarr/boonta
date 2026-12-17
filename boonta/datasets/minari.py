import jax
import numpy as np

from boonta import Timestep, Trajectory
from boonta.utils import Key, canonicalize_dtype


class Minari:
    length = 1

    def __init__(self, dataset_id: str):
        import minari

        self.episodes = minari.load_dataset(dataset_id, download=True)
        self.size = self.episodes.total_steps

    def sample(self, key: Key, num_samples: int) -> Trajectory:
        indices = self.episodes.episode_indices
        if num_samples < self.size:
            generator = np.random.default_rng(np.asarray(jax.random.key_data(key)))
            indices = generator.permutation(indices)
        rows = load(self.episodes, indices, min(num_samples, self.size))
        return jax.tree.map(lambda leaf: np.swapaxes(leaf, 0, 1), rows)

    def close(self) -> None:
        pass


def convert(episode) -> Trajectory:
    def pair(first, second):
        return np.stack([np.asarray(first), np.asarray(second)], axis=1)

    def prior(leaf):
        leaf = np.asarray(leaf)
        return np.concatenate([np.zeros_like(leaf[:1]), leaf[:-1]])

    starts = np.zeros_like(np.asarray(episode.terminations))
    starts[0] = True
    return Trajectory(
        timesteps=Timestep(
            obs=jax.tree.map(
                lambda leaf: pair(leaf[:-1], leaf[1:]), episode.observations
            ),
            reward=pair(prior(episode.rewards), episode.rewards),
            terminated=pair(starts, episode.terminations),
            truncated=pair(np.zeros_like(starts), episode.truncations),
        ),
        actions=jax.tree.map(lambda leaf: np.asarray(leaf)[:, None], episode.actions),
        aux={},
    )


def stack(*leaves) -> np.ndarray:
    joined = np.concatenate(leaves)
    return joined.astype(canonicalize_dtype(joined.dtype))


def load(episodes, indices, rows: int) -> Trajectory:
    chosen, size = [], 0
    for episode in episodes.iterate_episodes(indices):
        chosen.append(convert(episode))
        size += len(episode.rewards)
        if size >= rows:
            break
    return jax.tree.map(lambda *leaves: stack(*leaves)[:rows], *chosen)
