import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import (
    LogInfo,
    Mixture,
    RecordMultiAgentEpisodeStatistics,
)
from boonta.networks import distributions
from boonta.utils import Array, Key, broadcast
from boonta.utils.typing import Carry

from . import schedules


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

        empty_cells = obs["grid"][..., 2].reshape((*batch_shape, height * width)) > 0
        legal = jnp.concatenate(
            [empty_cells, jnp.ones((*batch_shape, 1), dtype=jnp.bool_)], axis=-1
        )
        logits = jnp.where(legal, raw_logits, jnp.float32(-1e6))

        distribution = distributions.categorical(logits, temperature)
        value = nn.Dense(1, name="value_head")(latent).astype(jnp.float32)
        return carry, (distribution, value)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.torso.initialize_carry(key, input_shape)


def make(cfg):
    env_ids = cfg.environment.env_id
    if isinstance(env_ids, str):
        env_ids = [env_ids]
    variants = [
        environments.make(cfg.environment.namespace, env_id, kwargs=cfg.environment.get("kwargs"))
        for env_id in env_ids
    ]
    env = Mixture(variants[0], [variant.init for variant in variants])
    num_agents = env.num_agents
    _, sample_ts = jax.eval_shape(env.init, jax.random.key(0))
    info_keys = tuple(cfg.environment.get("info_keys", tuple(sample_ts.info.keys())))
    env = instantiate(cfg.environment.auto_reset, env)

    network = SpatialNetwork(
        torso=instantiate(cfg.stack),
        features=cfg.cell.features,
        channels=16,
    )
    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs
        * cfg.podracer.config.num_steps
        * num_agents,
    )
    weight_decay = cfg.optimizer.get("weight_decay")
    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adamw(learning_rate, weight_decay=weight_decay)
            if weight_decay
            else optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    if info_keys:
        env = LogInfo(env, keys=info_keys, tags=())
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
