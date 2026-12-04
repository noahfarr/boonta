import flax.linen as nn
import jax.numpy as jnp

from boonta.networks import distributions
from boonta.utils import Array, Key, broadcast
from boonta.utils.typing import Carry


class SpatialNetwork(nn.Module):
    torso: nn.Module
    features: int = 128
    channels: int = 16

    @nn.compact
    def __call__(
        self,
        obs: dict[str, Array],
        action: Array | None = None,
        reward: Array | None = None,
        done: Array | None = None,
        carry: Carry = None,
        temperature: float | Array = 1.0,
        **kwargs,
    ):
        del action
        grid = obs["grid"].astype(jnp.float32)
        proprio = obs["proprio"].astype(jnp.float32)
        batch_shape = grid.shape[:-3]
        height, width, _ = grid.shape[-3:]

        previous_reward = (
            jnp.zeros((*batch_shape, 1), dtype=jnp.float32)
            if reward is None
            else reward.astype(jnp.float32)[..., None]
        )
        if done is not None and reward is not None:
            previous_reward = jnp.where(
                broadcast(done, previous_reward),
                jnp.zeros_like(previous_reward),
                previous_reward,
            )

        flat_grid = grid.reshape((-1, height, width, grid.shape[-1]))
        flat_proprio = proprio.reshape((-1, 1, 1, proprio.shape[-1]))
        spatial_input = jnp.concatenate(
            [
                flat_grid,
                jnp.broadcast_to(
                    flat_proprio, (flat_grid.shape[0], height, width, proprio.shape[-1])
                ),
            ],
            axis=-1,
        )

        spatial_features = nn.relu(
            nn.Conv(self.channels, (3, 3), padding="SAME", name="stem_conv")(
                spatial_input
            )
        )
        spatial_features = nn.relu(
            spatial_features
            + nn.Conv(self.channels, (3, 3), padding="SAME", name="res_conv")(
                spatial_features
            )
        )

        board_summary = jnp.concatenate(
            [
                spatial_features.mean(axis=(-3, -2)),
                spatial_features.max(axis=(-3, -2)),
            ],
            axis=-1,
        ).reshape((*batch_shape, 2 * self.channels))
        torso_input = nn.relu(
            nn.Dense(self.features, name="torso_proj")(
                jnp.concatenate([board_summary, proprio, previous_reward], axis=-1)
            )
        )
        carry, latent = self.torso(carry, torso_input, done, **kwargs)
        self.sow("intermediates", "features", latent, reduce_fn=lambda _, value: value)

        flat_latent = latent.reshape((-1, latent.shape[-1]))
        gamma = nn.Dense(self.channels, name="film_gamma")(flat_latent)[
            :, None, None, :
        ]
        beta = nn.Dense(self.channels, name="film_beta")(flat_latent)[:, None, None, :]
        conditioned_features = nn.relu(spatial_features * (1.0 + gamma) + beta)

        cell_logits = nn.Conv(1, (1, 1), name="policy_conv")(
            conditioned_features
        ).reshape((*batch_shape, height * width))
        pass_logit = nn.Dense(1, name="pass_head")(latent)
        raw_logits = jnp.concatenate([cell_logits, pass_logit], axis=-1)

        logits = jnp.where(obs["action_mask"], raw_logits, jnp.float32(-1e6))

        distribution = distributions.categorical(logits, temperature)
        value = nn.Dense(1, name="value_head")(latent).astype(jnp.float32)
        return carry, (distribution, value)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.torso.initialize_carry(key, input_shape)
