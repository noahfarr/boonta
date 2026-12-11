import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.flow_grpo import FlowGRPO
from boonta.environments.spaces import Space
from boonta.environments.wrappers import Group, RecordEpisodeStatistics
from boonta.environments.wrappers.wrapper import Wrapper
from boonta.networks import PI0, ViT
from boonta.networks.architectures.pi0 import Expert
from boonta.networks.layers import LoRA
from boonta.networks.pretrained import init_fn
from boonta.utils import load_pi0, load_tokenizer, load_weights
from boonta.utils.typing import Array, PyTree

from . import recipe

NUM_CAMERAS = 3
LANGUAGE_LENGTH = 48
WIDTH = 32


class PI0Action(Wrapper):
    def __init__(self, env, action_horizon: int, mean: Array, std: Array):
        super().__init__(env)
        self.action_horizon = action_horizon
        self.mean = mean
        self.std = std

    def action_space(self) -> Space:
        return Space(
            shape=(self.action_horizon, WIDTH),
            dtype=jnp.float32,
            low=-jnp.inf,
            high=jnp.inf,
        )

    def init(self, key):
        state, timestep = self._env.init(key)
        num_envs, *_ = timestep.action.shape
        action = jnp.zeros((num_envs, *self.action_space().shape), jnp.float32)
        return state, timestep.replace(action=action)

    def step(self, key, state, action):
        chunk_size, action_dim = self._env.action_space().shape
        executed = action[:, :chunk_size, :action_dim] * self.std + self.mean
        state, timestep = self._env.step(key, state, jnp.clip(executed, -1.0, 1.0))
        return state, timestep.replace(action=action)

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def observe(self, state):
        return self._env.observe(state)


class PI0Velocity(nn.Module):
    pi0: PI0
    weights: PyTree
    language: Array
    language_mask: Array
    state_mean: Array
    state_std: Array
    rank: int
    alpha: float

    @nn.compact
    def __call__(self, obs, x, time):
        base = self.variable("frozen_params", "base", init_fn(self.weights)).value
        params = LoRA(rank=self.rank, alpha=self.alpha)(base)

        image = obs["image"].astype(jnp.float32) / 127.5 - 1.0
        num_envs, num_cameras, *frame = image.shape
        empty = -jnp.ones((num_envs, NUM_CAMERAS - num_cameras, *frame), jnp.float32)
        image_mask = jnp.broadcast_to(
            jnp.arange(NUM_CAMERAS) < num_cameras, (num_envs, NUM_CAMERAS)
        )
        state = (obs["proprioception"] - self.state_mean) / self.state_std
        _, state_dim = state.shape
        inputs = {
            "image": jnp.concatenate([image, empty], axis=1),
            "image_mask": image_mask,
            "language": jnp.broadcast_to(self.language, (num_envs, LANGUAGE_LENGTH)),
            "language_mask": jnp.broadcast_to(
                self.language_mask, (num_envs, LANGUAGE_LENGTH)
            ),
            "proprioception": jnp.pad(state, ((0, 0), (0, WIDTH - state_dim))),
        }
        return self.pi0.apply({"params": params}, inputs, x, time)


def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    dtype: str = "bfloat16",
    param_dtype: str = "bfloat16",
    learning_rate: float = 3e-4,
    max_grad_norm: float = 1.0,
    rank: int = 32,
    alpha: float = 64.0,
    repo_id: str = "lerobot/pi0_libero_base",
    tokenizer_id: str = "google/paligemma-3b-pt-224",
):
    env = environments.make(**environment)

    weights = {
        name.removeprefix("model."): np.asarray(weight)
        for name, weight in load_weights(repo_id).items()
    }
    state_mean = weights["normalize_inputs.buffer_observation_state.mean"]
    state_std = weights["normalize_inputs.buffer_observation_state.std"]
    action_mean = weights["unnormalize_outputs.buffer_action.mean"]
    action_std = weights["unnormalize_outputs.buffer_action.std"]

    tokenizer = load_tokenizer(tokenizer_id)
    tokens = tokenizer.encode(f"{env.language_instruction}\n").ids[:LANGUAGE_LENGTH]
    language = np.zeros(LANGUAGE_LENGTH, np.int32)
    language[: len(tokens)] = tokens
    language_mask = np.arange(LANGUAGE_LENGTH) < len(tokens)

    dtype = jnp.dtype(dtype)
    param_dtype = jnp.dtype(param_dtype)
    pi0 = PI0(
        vision=ViT(
            patch_size=14,
            features=1152,
            num_layers=27,
            num_heads=16,
            hidden_dim=4304,
            dtype=dtype,
            param_dtype=param_dtype,
        ),
        experts=(
            Expert(features=2048, hidden_dim=16384),
            Expert(features=1024, hidden_dim=4096),
        ),
        vocab_size=257152,
        action_dim=WIDTH,
        action_horizon=50,
        num_layers=18,
        num_heads=8,
        num_groups=1,
        head_dim=256,
        max_wavelength=10_000.0,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    pretrained = load_pi0(
        pi0,
        weights,
        image_size=env.image_size,
        proprioception_dim=WIDTH,
        language_length=LANGUAGE_LENGTH,
        num_cameras=NUM_CAMERAS,
    )["params"]
    del weights

    env = PI0Action(env, pi0.action_horizon, action_mean, action_std)
    env = Group(
        env,
        num_steps=podracer.config.rollout_length,
        group_size=algorithm.group_size,
    )

    network = PI0Velocity(
        pi0=pi0,
        weights=jax.tree.map(np.asarray, pretrained),
        language=language,
        language_mask=language_mask,
        state_mean=state_mean,
        state_std=state_std,
        rank=rank,
        alpha=alpha,
    )

    agent = FlowGRPO(
        cfg=instantiate(algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
    )

    agent, env, pit, lap = instantiate(curriculum)(agent, env)
    env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
    return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}


def suite(rollout_length: int) -> dict:
    return {
        "podracer": {"config": {"rollout_length": rollout_length}},
        "algorithm": {"num_minibatches": rollout_length * 8},
    }


recipe(
    make,
    "flow_grpo",
    [
        "libero/libero_spatial",
        "libero/libero_object",
        "libero/libero_goal",
        "libero/libero_10",
        "libero/libero_90",
    ],
    hyperparameters={
        "": {
            "num_steps": 2_000_000,
            "environment": {
                "num_envs": 32,
                "kwargs": {
                    "group_size": "${algorithm.group_size}",
                    "chunk_size": 10,
                },
            },
            "algorithm": {
                "group_size": 8,
            },
        },
        "libero/libero_spatial": suite(28),
        "libero/libero_object": suite(28),
        "libero/libero_goal": suite(30),
        "libero/libero_10": suite(52),
        "libero/libero_90": suite(40),
    },
)
