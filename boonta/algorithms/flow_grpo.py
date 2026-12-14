from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import Timestep, Trajectory
from boonta.utils.typing import Array, Key, PyTree

from .advantage_estimators import group_relative_advantage_estimator


@struct.dataclass(frozen=True)
class FlowGRPOState:
    params: PyTree
    reference_params: PyTree
    optimizer_state: optax.OptState


@dataclass
class FlowGRPO:
    network: nn.Module
    optimizer: optax.GradientTransformation
    group_size: int
    num_minibatches: int
    update_epochs: int
    clip_coefficient: float
    kl_coefficient: float
    gamma: float
    action_shape: tuple[int, ...]
    num_denoising_steps: int = 10
    noise_level: float = 0.7
    advantage_clip: float = 5.0
    auxiliary_losses: tuple[Callable, ...] = ()
    advantage_estimator: Callable = group_relative_advantage_estimator

    def times(self) -> Array:
        return jnp.linspace(1.0, 0.0, self.num_denoising_steps + 1)

    def transition(
        self,
        params: PyTree,
        obs: PyTree,
        x: Array,
        time: Array,
        next_time: Array,
        noise_level: float,
    ) -> tuple[Array, Array]:
        velocity = self.network.apply(params, obs, x, time=time).astype(jnp.float32)
        x = x.astype(jnp.float32)
        axes = tuple(range(1, x.ndim))
        time = jnp.expand_dims(time, axes)
        dt = jnp.expand_dims(next_time, axes) - time
        _, sigma_max, *_ = self.times()
        std = noise_level * jnp.sqrt(
            time / (1.0 - jnp.where(time == 1.0, sigma_max, time))
        )
        mean = (
            x * (1.0 + std**2 / (2.0 * time) * dt)
            + velocity * (1.0 + std**2 * (1.0 - time) / (2.0 * time)) * dt
        )
        return mean, std * jnp.sqrt(-dt)

    def log_prob(self, x: Array, mean: Array, scale: Array) -> Array:
        scale = jnp.maximum(scale, 1e-8)
        log_density = (
            -((x - mean) ** 2) / (2.0 * scale**2)
            - jnp.log(scale)
            - 0.5 * jnp.log(2.0 * jnp.pi)
        )
        return log_density.mean(axis=tuple(range(1, log_density.ndim)))

    def init(self, key: Key, timestep: Timestep) -> tuple[FlowGRPOState, PyTree]:
        batch_size, *_ = timestep.reward.shape
        params = self.network.init(
            key,
            timestep.obs,
            jnp.zeros((batch_size, *self.action_shape), jnp.float32),
            time=jnp.ones((batch_size,), jnp.float32),
        )
        state = FlowGRPOState(
            params=params,
            reference_params=params,
            optimizer_state=self.optimizer.init(params["params"]),
        )
        return state, None

    def step(
        self,
        state: FlowGRPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[FlowGRPOState, PyTree, Array, PyTree]:
        noise_key, *keys = jax.random.split(key, self.num_denoising_steps + 1)
        batch_size, *_ = timestep.reward.shape
        times = jnp.broadcast_to(
            jnp.expand_dims(self.times(), -1),
            (self.num_denoising_steps + 1, batch_size),
        )
        noise_level = self.noise_level * temperature

        def denoise(x, inputs):
            key, time, next_time = inputs
            mean, scale = self.transition(
                state.params, timestep.obs, x, time, next_time, noise_level
            )
            next_x = mean + scale * jax.random.normal(key, mean.shape)
            return next_x, (next_x, self.log_prob(next_x, mean, scale))

        x = jax.random.normal(noise_key, (batch_size, *self.action_shape), jnp.float32)
        action, (latents, log_probs) = jax.lax.scan(
            denoise, x, (jnp.stack(keys), times[:-1], times[1:])
        )
        latents = jnp.concatenate([jnp.expand_dims(x, 0), latents])
        return (
            state,
            carry,
            action,
            {
                "latents": jnp.swapaxes(latents, 0, 1),
                "log_probs": jnp.swapaxes(log_probs, 0, 1),
            },
        )

    def update(
        self, state: FlowGRPOState, key: Key, trajectory: Trajectory
    ) -> FlowGRPOState:
        num_steps, num_envs = trajectory.rewards.shape
        batch_size = num_steps * num_envs
        num_denoising_steps = self.num_denoising_steps
        times = self.times()

        def loss_fn(
            params: PyTree, observations: PyTree, aux: PyTree
        ) -> tuple[Array, tuple]:
            minibatch_size, *_ = aux["advantages"].shape

            def expand(leaf: Array) -> Array:
                return jnp.repeat(leaf, num_denoising_steps, axis=0)

            def flatten(leaf: Array) -> Array:
                return leaf.reshape(
                    minibatch_size * num_denoising_steps, *leaf.shape[2:]
                )

            latents = aux["latents"]
            obs = jax.tree.map(expand, observations)
            x = flatten(latents[:, :-1])
            next_x = flatten(latents[:, 1:])
            old_log_prob = flatten(aux["log_probs"])
            advantage = expand(aux["advantages"])
            mask = expand(aux["episode_mask"])
            time = jnp.tile(times[:-1], minibatch_size)
            next_time = jnp.tile(times[1:], minibatch_size)

            mean, scale = self.transition(
                params, obs, x, time, next_time, self.noise_level
            )
            log_prob = self.log_prob(next_x, mean, scale)
            ratio = jnp.exp(log_prob - old_log_prob)
            num_unmasked = jnp.maximum(mask.sum(), 1.0)
            actor_loss = (
                -jnp.minimum(
                    ratio * advantage,
                    jnp.clip(
                        ratio,
                        1.0 - self.clip_coefficient,
                        1.0 + self.clip_coefficient,
                    )
                    * advantage,
                )
                * mask
            ).sum() / num_unmasked

            if self.kl_coefficient > 0.0:
                reference_mean, _ = self.transition(
                    state.reference_params,
                    obs,
                    x,
                    time,
                    next_time,
                    self.noise_level,
                )
                squared_distance = (mean - jax.lax.stop_gradient(reference_mean)) ** 2
                reference_kl = (
                    (squared_distance / (2.0 * jnp.maximum(scale, 1e-8) ** 2)).mean(
                        axis=tuple(range(1, squared_distance.ndim))
                    )
                    * mask
                ).sum() / num_unmasked
            else:
                reference_kl = jnp.zeros(())

            approximate_kl = ((old_log_prob - log_prob) * mask).sum() / num_unmasked
            clip_fraction = (
                (jnp.abs(ratio - 1.0) > self.clip_coefficient).astype(jnp.float32)
                * mask
            ).sum() / num_unmasked
            loss = actor_loss + self.kl_coefficient * reference_kl

            def apply(params: PyTree) -> Array:
                return self.network.apply(params, obs, x, time=time)

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    log_prob=log_prob,
                    old_log_prob=old_log_prob,
                    mask=mask,
                )
            return loss, (actor_loss, reference_kl, approximate_kl, clip_fraction)

        advantages, episode_mask = self.advantage_estimator(
            trajectory, self.gamma, self.group_size
        )
        advantages = jnp.clip(
            advantages, -self.advantage_clip, self.advantage_clip
        )
        batch = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1).reshape(
                -1, self.num_minibatches, *x.shape[2:]
            ),
            (
                trajectory.observations,
                {
                    **trajectory.aux,
                    "advantages": advantages,
                    "episode_mask": episode_mask,
                },
            ),
        )

        def minibatch_fn(
            state: FlowGRPOState, indices: Array
        ) -> tuple[FlowGRPOState, None]:
            observations, aux = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                batch,
            )
            advantages = aux["advantages"]
            episode_mask = aux["episode_mask"]
            (_, outputs), grads = jax.value_and_grad(loss_fn, has_aux=True, allow_int=True)(
                state.params, observations, aux
            )
            actor_loss, reference_kl, approximate_kl, clip_fraction = outputs
            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/reference_kl": reference_kl,
                    "actor/approximate_kl": approximate_kl,
                    "actor/clip_fraction": clip_fraction,
                    "actor/advantage": (advantages * episode_mask).sum()
                    / jnp.maximum(episode_mask.sum(), 1.0),
                }
            )
            updates, optimizer_state = self.optimizer.update(
                grads["params"], state.optimizer_state, state.params["params"]
            )
            params = {
                **state.params,
                "params": optax.apply_updates(state.params["params"], updates),
            }
            return state.replace(params=params, optimizer_state=optimizer_state), None

        def epoch_fn(state: FlowGRPOState, key: Key) -> tuple[FlowGRPOState, None]:
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(key, batch_size // self.num_minibatches),
                self.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)
            return state, None

        state, _ = jax.lax.scan(
            epoch_fn, state, jax.random.split(key, self.update_epochs)
        )
        return state
