import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory


@struct.dataclass(frozen=True)
class FineWebState:
    windows: jax.Array = struct.field(metadata={"partition_spec": P("data")})
    cursor: jax.Array


class FineWeb:
    def __init__(self, dataset_id, length=1024, pool_size=1200, seed=42):
        self.tokens = np.memmap(dataset_id, dtype="<u2", mode="r")
        token_count, *_ = self.tokens.shape
        if token_count <= length:
            raise ValueError("The token file is shorter than one training window.")
        self.length, self.pool_size, self.seed = length, pool_size, seed

    def pool(self, seed):
        token_count, *_ = self.tokens.shape
        starts = np.random.default_rng(seed).integers(
            0, token_count - self.length, self.pool_size
        )
        windows = np.stack(
            [self.tokens[start : start + self.length + 1] for start in starts]
        ).astype(np.int32)
        return FineWebState(windows, np.int32(0))

    def init(self):
        return self.pool(self.seed)

    def update(self, state, key, sharding):
        if int(jax.device_get(state.cursor)) < self.pool_size:
            return state
        seed = int(np.asarray(jax.random.bits(key, (), dtype=np.uint32)))
        return jax.device_put(self.pool(seed), sharding)

    def sample(self, state, key, batch_shape):
        batch_size, length = batch_shape
        if length != self.length:
            raise ValueError(
                f"FineWeb expects (batch, {self.length}), got {batch_shape}."
            )
        indices = (state.cursor + jnp.arange(batch_size)) % self.pool_size
        tokens = jnp.swapaxes(jnp.asarray(state.windows)[indices], 0, 1)
        terminated = jnp.zeros_like(tokens, bool).at[0].set(True)
        truncated = jnp.zeros_like(tokens, bool)
        trajectory = Trajectory(
            timesteps=Timestep(obs=tokens, terminated=terminated, truncated=truncated),
            actions=tokens[1:],
            aux={},
        )
        return state.replace(cursor=state.cursor + batch_size), trajectory

    def close(self):
        pass
