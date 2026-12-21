from collections.abc import Callable

import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array


class FeatureExtractor(nn.Module):
    observation_extractor: Callable
    action_extractor: Callable | None = None
    concatenate: bool = True

    @nn.compact
    def __call__(
        self,
        obs: Array,
        action: Array | None = None,
        **kwargs: Array,
    ) -> Array | dict[str, Array]:
        if self.action_extractor is None:
            return self.observation_extractor(obs)

        if action is None and isinstance(obs, dict):
            features = {
                "obs": self.observation_extractor(obs["obs"]),
                "action": self.action_extractor(obs["action"]),
            }
        else:
            features = {
                "obs": self.observation_extractor(obs),
                "action": self.action_extractor(action),
            }

        if self.concatenate:
            return jnp.concatenate(list(features.values()), axis=-1)

        return features
