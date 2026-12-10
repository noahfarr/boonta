from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import (Timestep, Transition, canonicalize_dtype,
                          remove_time_axis)


from boonta.utils.typing import Array, Key, PyTree

from .advantage_estimators import group_relative_advantage_estimator


@struct.dataclass(frozen=True)
class RecurrentGRPOConfig:
    group_size: int
    num_minibatches: int
    update_epochs: int
    clip_coefficient: float
    kl_coefficient: float
    gamma: float


@struct.dataclass(frozen=True)
class RecurrentGRPOState:
    step: Array
    params: PyTree
    reference_params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentGRPO:
    cfg: RecurrentGRPOConfig
    network: nn.Module
    optimizer: optax.GradientTransformation
    auxiliary_losses: tuple[Callable, ...] = ()
    advantage_estimator: Callable = group_relative_advantage_estimator

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentGRPOState, PyTree]:
        network_key, carry_key = jax.random.split(key)

        carry = self.network.initialize_carry(carry_key, (*timestep.reward.shape, 1))
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            sequence.action,
            sequence.reward,
            sequence.done,
            carry=carry,
            temperature=1.0,
        )

        state = RecurrentGRPOState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            reference_params=params,
            optimizer_state=self.optimizer.init(params["params"]),
        )

        return state, carry

    def step(
        self,
        state: RecurrentGRPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[RecurrentGRPOState, PyTree, Array, PyTree]:
        sequence = timestep.to_sequence()
        carry, dist = self.network.apply(
            state.params,
            sequence.obs,
            sequence.action,
            sequence.reward,
            sequence.done,
            carry=carry,
            temperature=temperature,
        )
        action, log_prob = dist.sample_and_log_prob(seed=key)

        aux = {"log_prob": remove_time_axis(log_prob)}
        return state, carry, remove_time_axis(action), aux

    def update(
        self, state: RecurrentGRPOState, key: Key, transitions: Transition
    ) -> RecurrentGRPOState:
        num_steps, num_envs = transitions.second.reward.shape

        def loss_fn(
            params: PyTree, trajectory: Transition, carry: PyTree
        ) -> tuple[Array, tuple]:
            advantages = trajectory.aux["advantages"]
            episode_mask = trajectory.aux["episode_mask"]

            timesteps = trajectory.first
            (_, dist), variables = self.network.apply(
                params,
                timesteps.obs,
                timesteps.action,
                timesteps.reward,
                timesteps.done,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )

            log_probs = dist.log_prob(trajectory.second.action)
            entropy = (dist.entropy() * episode_mask).sum() / jnp.maximum(
                episode_mask.sum(), 1.0
            )
            ratio = jnp.exp(log_probs - trajectory.aux["log_prob"])
            approximate_kl = (
                (trajectory.aux["log_prob"] - log_probs) * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)
            clip_fraction = (
                (jnp.abs(ratio - 1.0) > self.cfg.clip_coefficient).astype(jnp.float32)
                * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)
            actor_loss = (
                -(
                    jnp.minimum(
                        ratio * advantages,
                        jnp.clip(
                            ratio,
                            1.0 - self.cfg.clip_coefficient,
                            1.0 + self.cfg.clip_coefficient,
                        )
                        * advantages,
                    )
                    * episode_mask
                ).sum()
                / jnp.maximum(episode_mask.sum(), 1.0)
            )

            log_ratio = trajectory.aux["reference_log_prob"] - log_probs
            reference_kl = (
                (jnp.exp(log_ratio) - log_ratio - 1.0) * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)

            loss = actor_loss + self.cfg.kl_coefficient * reference_kl

            def apply(params: PyTree, temperature: float) -> PyTree:
                _, dist = self.network.apply(
                    params,
                    timesteps.obs,
                    timesteps.action,
                    timesteps.reward,
                    timesteps.done,
                    carry=carry,
                    temperature=temperature,
                )
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + jnp.mean(auxiliary_loss(
                    params=params,
                    apply=apply,
                    transitions=trajectory,
                    dist=dist,
                    carry=carry,
                    variables=variables,
                ))
            return loss, (
                variables,
                actor_loss,
                reference_kl,
                entropy,
                approximate_kl,
                clip_fraction,
            )

        initial_carry = transitions.start
        transitions = transitions.replace(carry=None)
        advantages, episode_mask = self.advantage_estimator(
            transitions, self.cfg.gamma, self.cfg.group_size
        )
        trajectory = transitions.replace(
            aux={
                **transitions.aux,
                "advantages": advantages,
                "episode_mask": episode_mask,
            }
        )

        sequences = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trajectory.first)
        _, reference = self.network.apply(
            state.reference_params,
            sequences.obs,
            sequences.action,
            sequences.reward,
            sequences.done,
            carry=initial_carry,
            temperature=1.0,
        )
        reference_log_prob = reference.log_prob(
            jnp.swapaxes(trajectory.second.action, 0, 1)
        )
        trajectory = trajectory.replace(
            aux={
                **trajectory.aux,
                "reference_log_prob": jnp.swapaxes(reference_log_prob, 0, 1),
            }
        )

        trajectory = jax.tree.map(
            lambda leaf: leaf.reshape(
                leaf.shape[0], -1, self.cfg.num_minibatches, *leaf.shape[2:]
            ),
            trajectory,
        )
        initial_carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.cfg.num_minibatches, *leaf.shape[1:]),
            initial_carry,
        )

        def minibatch_fn(
            state: RecurrentGRPOState, indices: Array
        ) -> tuple[RecurrentGRPOState, tuple]:
            minibatch = jax.tree.map(
                lambda leaf: jax.vmap(
                    lambda block, index: block[:, index], in_axes=(1, 0)
                )(leaf, indices),
                trajectory,
            )
            carry = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                initial_carry,
            )
            advantages = minibatch.aux["advantages"]
            episode_mask = minibatch.aux["episode_mask"]
            advantage = (advantages * episode_mask).sum() / jnp.maximum(
                episode_mask.sum(), 1.0
            )

            (_, aux), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, minibatch, carry)
            (
                variables,
                actor_loss,
                reference_kl,
                entropy,
                approximate_kl,
                clip_fraction,
            ) = aux
            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/reference_kl": reference_kl,
                    "actor/entropy": entropy,
                    "actor/approximate_kl": approximate_kl,
                    "actor/clip_fraction": clip_fraction,
                    "actor/advantage": advantage,
                }
            )

            updates, optimizer_state = self.optimizer.update(
                grads["params"], state.optimizer_state, state.params["params"]
            )
            variables = {
                name: variables.get(name, value) for name, value in state.params.items()
            }
            params = {
                **variables,
                "params": optax.apply_updates(state.params["params"], updates),
            }

            state = state.replace(
                params=params,
                optimizer_state=optimizer_state,
            )
            return state, None

        def epoch_fn(state, key):
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(key, num_envs // self.cfg.num_minibatches),
                self.cfg.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)

            return state, None

        keys = jax.random.split(key, self.cfg.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
