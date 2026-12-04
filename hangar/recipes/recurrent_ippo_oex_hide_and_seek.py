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
    Stagger,
)
from boonta.networks import distributions
from boonta.utils import Array, Key, broadcast
from boonta.utils.typing import Carry

from . import schedules


class EgocentricNetwork(nn.Module):
    torso: nn.Module
    num_actions: int
    features: int = 128
    hidden_features: int = 256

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
        grid = obs["grid"]
        *batch_shape, height, width = grid.shape
        depth = jnp.iinfo(grid.dtype).bits
        view = (grid[..., None] >> jnp.arange(depth, dtype=grid.dtype)) & 1
        view = view.reshape((*batch_shape, height * width * depth)).astype(jnp.float32)
        proprio = obs["proprio"].astype(jnp.float32)

        previous_reward = (
            jnp.zeros((*batch_shape, 1), dtype=jnp.float32)
            if reward is None
            else reward.astype(jnp.float32)[..., None]
        )
        if done is not None and reward is not None:
            previous_reward = jnp.where(
                broadcast(done, previous_reward), jnp.zeros_like(previous_reward), previous_reward
            )

        hidden = nn.relu(
            nn.Dense(self.hidden_features, name="encoder")(
                jnp.concatenate([view, proprio, previous_reward], axis=-1)
            )
        )
        torso_input = nn.relu(nn.Dense(self.features, name="torso_proj")(hidden))
        carry, latent = self.torso(carry, torso_input, done, **kwargs)
        self.sow("intermediates", "features", latent, reduce_fn=lambda _, value: value)

        logits = nn.Dense(self.num_actions, name="policy_head")(latent)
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
    num_actions = env.action_space().num_actions
    time_limit = env.time_limit()
    _, sample_ts = jax.eval_shape(env.init, jax.random.key(0))
    info_keys = tuple(cfg.environment.get("info_keys", tuple(sample_ts.info.keys())))
    env = instantiate(cfg.environment.auto_reset, env)
    env = Stagger(env, spread=time_limit)

    network = EgocentricNetwork(
        torso=instantiate(cfg.stack),
        num_actions=num_actions,
        features=cfg.cell.features,
    )
    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs * cfg.podracer.config.num_steps * num_agents,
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
