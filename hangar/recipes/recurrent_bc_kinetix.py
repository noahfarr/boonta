from functools import partial

import flax.linen as nn
import jax.numpy as jnp
import lox
import optax
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta import datasets, environments
from boonta.environments.wrappers import RecordEpisodeStatistics, Wrapper
from boonta.networks import Block, Categorical, Network, ViTLayer
from boonta.utils.typing import Dtype

from . import recipe

MASKED = -1e9


class Entities(nn.Module):
    features: int
    num_layers: int
    num_heads: int
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, obs, action=None, **kwargs):
        dense = partial(nn.Dense, dtype=self.dtype, param_dtype=self.param_dtype)
        entity = obs["entities"]
        groups = [
            (entity.polygons, entity.polygon_mask),
            (entity.circles, entity.circle_mask),
            (entity.joints, entity.joint_mask),
            (entity.thrusters, entity.thruster_mask),
        ]
        tokens, valid = [], []
        for tag, (fields, mask) in enumerate(groups):
            embedded = dense(self.features)(fields)
            *rows, _ = embedded.shape
            marker = jnp.zeros((*rows, len(groups)), embedded.dtype)
            marker = marker.at[..., tag].set(1.0)
            tokens.append(
                dense(self.features)(jnp.concatenate([embedded, marker], axis=-1))
            )
            valid.append(mask)
        tokens = jnp.concatenate(tokens, axis=-2)
        valid = jnp.concatenate(valid, axis=-1)

        *lead, entities, width = tokens.shape
        tokens = tokens.reshape(-1, entities, width)
        flat = valid.reshape(-1, entities)

        def attend(query_position, key_position, query_segment, key_segment, live):
            queries = jnp.take_along_axis(flat, query_position, axis=-1)
            keys = jnp.take_along_axis(flat, key_position, axis=-1) & live
            return (queries[:, :, None] & keys[:, None, :])[:, None]

        rows, *_ = tokens.shape
        for index in range(self.num_layers):
            _, tokens = ViTLayer(
                features=self.features,
                num_heads=self.num_heads,
                attention_mask=attend,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name=f"layers_{index}",
            )(None, tokens, jnp.zeros((rows, entities), bool))

        tokens = nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype)(tokens)
        weight = flat[..., None].astype(jnp.float32)
        pooled = jnp.sum(tokens.astype(jnp.float32) * weight, axis=-2) / jnp.maximum(
            jnp.sum(weight, axis=-2), 1.0
        )
        return {"features": pooled.reshape(*lead, width), "mask": obs["mask"]}


class Threaded(Block):
    inner: nn.Module

    @nn.compact
    def __call__(self, carry, x, done):
        carry, features = self.inner(carry, x["features"], done)
        return carry, {"features": features, "mask": x["mask"]}

    @nn.nowrap
    def initialize_carry(self, key, input_shape):
        return self.inner.initialize_carry(key, input_shape)


class Motors(nn.Module):
    values: tuple
    depth: int = 5
    width: int = 128
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        dense = partial(nn.Dense, dtype=self.dtype, param_dtype=self.param_dtype)
        hidden, active = x["features"], x["mask"]
        for _ in range(self.depth):
            hidden = nn.tanh(dense(self.width)(hidden))

        span = max(self.values)
        *lead, _ = hidden.shape
        logits = dense(len(self.values) * span)(hidden).astype(jnp.float32)
        logits = logits.reshape(*lead, len(self.values), span)

        allowed = jnp.arange(span) < jnp.asarray(self.values)[:, None]
        logits = jnp.where(active[..., None], logits, 0.0)
        return jnp.where(allowed, logits, MASKED)


class Scored(Wrapper):
    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        succeeded = jnp.asarray(timestep.info["GoalR"], jnp.float32)
        lox.log(
            {
                "episode_statistics/success_rate": jnp.where(
                    timestep.done, succeeded, jnp.nan
                )
            }
        )
        return state, timestep

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def action_mask(self, state):
        return self._env.action_mask(state)


class Dressed(Wrapper):
    def __init__(self, env, static):
        super().__init__(env)
        self.static = static

    def dress(self, state, timestep):
        from kinetix.data.bc_utils import get_valid_action_mask

        width = self.static.num_motor_bindings + self.static.num_thruster_bindings
        batch, *_ = jnp.shape(timestep.obs.polygon_mask)
        action = jnp.zeros((batch, width), jnp.int32)
        mask = get_valid_action_mask(
            getattr(state, "unwrapped", state), self.static, action
        )
        return timestep.replace(obs={"entities": timestep.obs, "mask": mask})

    def init(self, key):
        state, timestep = self._env.init(key)
        return state, self.dress(state, timestep)

    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        return state, self.dress(state, timestep)

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def action_mask(self, state):
        return self._env.action_mask(state)


def statics(dataset):
    from kinetix.environment import StaticEnvParams

    return StaticEnvParams(
        num_polygons=dataset.kwargs.num_polygons,
        num_circles=dataset.kwargs.num_circles,
        num_joints=dataset.kwargs.num_joints,
        num_thrusters=dataset.kwargs.num_thrusters,
        frame_skip=dataset.kwargs.frame_skip,
    )


def cardinality(static) -> tuple:
    return tuple([3] * static.num_motor_bindings + [2] * static.num_thruster_bindings)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    dataset,
    stack,
    dtype,
    param_dtype,
    learning_rate: float = 0.0003,
    max_grad_norm: float = 0.5,
    actor_depth: int = 5,
    actor_width: int = 128,
    features: int = 128,
    num_heads: int = 8,
    num_layers: int = 2,
):
    static = statics(dataset)
    offline_dataset = datasets.make(**dataset)

    spec = OmegaConf.to_container(environment, resolve=True)
    spec.setdefault("kwargs", {})["static_env_params"] = static
    if spec.pop("holdout_levels", False):
        source = spec.pop("levels_from", None)
        bank = offline_dataset.levels()
        if source:
            elsewhere = OmegaConf.to_container(dataset, resolve=True)
            elsewhere["dataset_id"] = source
            bank = datasets.make(**elsewhere).levels()
        if bank is None:
            raise ValueError(
                "The environment evaluates on held-out dataset levels, but the "
                "dataset reserved none. Set dataset.kwargs.val_shards above 0."
            )
        spec["env_id"] = None
        spec["kwargs"]["levels"] = bank
    env = environments.make(**spec)
    env = instantiate(environment.auto_reset, env)

    network = Network(
        feature_extractor=Entities(
            features=features,
            num_layers=num_layers,
            num_heads=num_heads,
            dtype=dtype,
            param_dtype=param_dtype,
        ),
        torso=Threaded(instantiate(stack)),
        head=Categorical(
            Motors(
                values=cardinality(static),
                depth=actor_depth,
                width=actor_width,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        ),
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env)
    env = Scored(env)
    env = Dressed(env, static)
    return {
        "algorithm": agent,
        "environment": env,
        "dataset": offline_dataset,
        "pit": pit,
    }


recipe(
    make,
    "recurrent_bc",
    "kinetix",
    podracer="quadinaros",
    groups={
        "torso": "gru",
        "stack": "default",
        "dataset": "kinetix/offline_m",
    },
    search_space={
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 3e-5,
            "max": 0.003,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
    },
    hyperparameters={
        "kinetix": {
            "environment": {
                "num_envs": 64,
            },
            "podracer": {
                "buffer_size": 2048,
            },
        },
        "kinetix/holdout_levels": {
            "environment": {
                "num_envs": 256,
            },
        },
        "kinetix/holdout_m": {
            "environment": {
                "num_envs": 256,
            },
        },
        "kinetix/holdout_s": {
            "environment": {
                "num_envs": 256,
            },
        },
    },
)
