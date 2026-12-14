from collections.abc import Callable

import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array


class FeatureExtractor(nn.Module):
    observation_extractor: Callable
    action_extractor: Callable | None = None

    @nn.compact
    def __call__(
        self,
        obs: Array,
        action: Array | None = None,
        **kwargs: Array,
    ) -> Array:
        embeddings = [self.observation_extractor(obs)]
        if self.action_extractor is not None:
            embeddings.append(self.action_extractor(action))
        return jnp.concatenate(embeddings, axis=-1)
