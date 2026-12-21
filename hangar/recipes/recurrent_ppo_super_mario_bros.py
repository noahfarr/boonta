import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from hydra.utils import instantiate
from optax.contrib._muon import MuonDimensionNumbers

from boonta import environments
from boonta.environments.pynes import super_mario_bros
from boonta.environments.wrappers import (
    LogInfo,
    RecordEpisodeStatistics,
    TransformReward,
)
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.utils import log_schedule

from . import recipe


class NatureCNN(nn.Module):
    features: int
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        dtype = self.dtype or jnp.float32
        hidden = jnp.moveaxis(obs, -3, -1).astype(dtype) * jnp.asarray(
            1.0 / 255.0, dtype
        )
        hidden = nn.relu(
            nn.Conv(
                32,
                (8, 8),
                strides=(4, 4),
                padding="VALID",
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(hidden)
        )
        hidden = nn.relu(
            nn.Conv(
                64,
                (4, 4),
                strides=(2, 2),
                padding="VALID",
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(hidden)
        )
        hidden = nn.relu(
            nn.Conv(
                64,
                (3, 3),
                strides=(1, 1),
                padding="VALID",
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(hidden)
        )
        hidden = hidden.reshape(hidden.shape[:-3] + (-1,))
        return nn.relu(
            nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype)(
                hidden
            )
        )


class Memory(nn.Module):
    features: int
    hidden_features: int = 512
    dtype: jnp.dtype | None = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        dtype = self.dtype or jnp.float32
        hidden = obs.astype(dtype) * jnp.asarray(1.0 / 255.0, dtype)
        hidden = nn.gelu(
            nn.Dense(
                self.hidden_features, dtype=self.dtype, param_dtype=self.param_dtype
            )(hidden)
        )
        return nn.gelu(
            nn.Dense(self.features, dtype=self.dtype, param_dtype=self.param_dtype)(
                hidden
            )
        )


def make(
    *,
    environment,
    algorithm,
    curriculum,
    torso,
    stack,
    podracer,
    num_steps,
    dtype,
    param_dtype,
    learning_rate: float = 1e-3,
    max_grad_norm: float = 0.5,
    weight_decay: float = 0.0,
    reward_scale: float = 1000.0,
):
    env = environments.make(**environment)
    num_actions = env.action_space().num_actions
    env = instantiate(environment.auto_reset, env)

    senses = NatureCNN if environment.kwargs.pixels else Memory
    network = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=senses(
                features=torso.features, dtype=dtype, param_dtype=param_dtype
            )
        ),
        torso=instantiate(stack),
        head=ActorCritic(
            actor=Categorical(
                nn.Dense(
                    num_actions,
                    use_bias=False,
                    dtype=jnp.float32,
                    param_dtype=param_dtype,
                )
            ),
            critic=nn.Dense(
                1, use_bias=False, dtype=jnp.float32, param_dtype=param_dtype
            ),
        ),
    )

    gradient_steps = (
        num_steps
        // (environment.num_envs * podracer.rollout_length)
        * algorithm.update_epochs
        * algorithm.num_minibatches
    )
    schedule = log_schedule(
        optax.cosine_decay_schedule(learning_rate, gradient_steps),
        "optimizer/learning_rate",
    )

    agent = instantiate(algorithm)(
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.contrib.muon(
                schedule,
                weight_decay=weight_decay,
                muon_weight_dimension_numbers=lambda params: jax.tree.map(
                    lambda p: MuonDimensionNumbers(-2, -1) if p.ndim >= 2 else None,
                    params,
                ),
            ),
        ),
    )

    agent, env, pit = instantiate(curriculum)(agent, env)
    env = LogInfo(env, keys=super_mario_bros.KEYS)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    env = TransformReward(env, fn=lambda reward: reward / reward_scale)
    return {"algorithm": agent, "environment": env, "pit": pit}


recipe(
    make,
    "recurrent_ppo",
    "pynes/super_mario_bros",
    groups={
        "torso": "gru",
        "stack": "default",
    },
    search_space={
        "num_steps": {
            "distribution": "log_normal",
            "min": 5_000_000,
            "max": 100_000_000,
            "center": "${num_steps}",
        },
        "environment.num_envs": {
            "distribution": "uniform_pow2",
            "min": 512,
            "max": 8192,
            "center": "${environment.num_envs}",
        },
        "podracer.rollout_length": {
            "distribution": "uniform_pow2",
            "min": 16,
            "max": 256,
            "center": "${podracer.rollout_length}",
        },
        "algorithm.num_minibatches": {
            "distribution": "uniform_pow2",
            "min": 1,
            "max": 64,
            "center": "${algorithm.num_minibatches}",
        },
        "algorithm.update_epochs": {
            "distribution": "int_uniform",
            "min": 1,
            "max": 8,
            "center": "${algorithm.update_epochs}",
        },
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.01,
            "center": "${recipe.learning_rate}",
        },
        "recipe.max_grad_norm": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 10.0,
            "center": "${recipe.max_grad_norm}",
        },
        "algorithm.gamma": {
            "distribution": "logit_normal",
            "min": 0.9,
            "max": 0.999,
            "center": "${algorithm.gamma}",
        },
        "algorithm.gae_lambda": {
            "distribution": "logit_normal",
            "min": 0.5,
            "max": 0.99,
            "center": "${algorithm.gae_lambda}",
        },
        "algorithm.clip_coefficient": {
            "distribution": "uniform",
            "min": 0.05,
            "max": 0.5,
            "center": "${algorithm.clip_coefficient}",
        },
        "algorithm.entropy_coefficient": {
            "distribution": "log_normal",
            "min": 1e-4,
            "max": 0.3,
            "center": "${algorithm.entropy_coefficient}",
        },
        "algorithm.value_coefficient": {
            "distribution": "log_normal",
            "min": 0.1,
            "max": 5.0,
            "center": "${algorithm.value_coefficient}",
        },
        "torso.features": {
            "distribution": "uniform_pow2",
            "min": 64,
            "max": 1024,
            "center": "${torso.features}",
        },
        "recipe.weight_decay": {
            "distribution": "log_normal",
            "min": 1e-5,
            "max": 0.1,
            "center": "${recipe.weight_decay}",
        },
    },
    hyperparameters={
        "": {
            "podracer": {
                "rollout_length": 128,
            },
            "environment": {
                "num_envs": 64,
            },
        },
        "pynes/super_mario_bros": {
            "num_steps": 50_000_000,
            "environment": {
                "num_envs": 4096,
            },
            "podracer": {
                "rollout_length": 64,
            },
            "mesh": {
                "num_devices": 1,
            },
            "torso": {
                "features": 256,
                "dtype": "bfloat16",
            },
            "algorithm": {
                "num_minibatches": 8,
                "update_epochs": 1,
                "clip_coefficient": 0.2,
                "clip_value_loss": True,
                "entropy_coefficient": 0.01,
                "value_coefficient": 0.5,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "normalize_advantage": True,
            },
            "dtype": "bfloat16",
        },
    },
)
