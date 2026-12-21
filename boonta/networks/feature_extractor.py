from typing import Callable

import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Array


class FeatureExtractor(nn.Module):
    observation_extractor: Callable
    action_extractor: Callable | None = None

    @nn.compact
    def __call__(
        self,
        obs: Array | dict[str, Array],
        action: Array | None = None,
        **kwargs: Array,
    ) -> Array:
        if self.action_extractor is None:
            return self.observation_extractor(obs)
        if action is None and isinstance(obs, dict):
            obs, action = obs["obs"], obs["action"]
        return jnp.concatenate(
            [self.observation_extractor(obs), self.action_extractor(action)],
            axis=-1,
        )
