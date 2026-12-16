from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta import Timestep, Trajectory
from boonta.target_estimators import group_relative_advantage_estimator
from boonta.utils import permute, remove_time_axis
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class RecurrentGRPOState:
    params: PyTree
    reference_params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentGRPO:
    network: nn.Module
    optimizer: optax.GradientTransformation
    group_size: int
    num_minibatches: int
    update_epochs: int
    clip_coefficient: float
    kl_coefficient: float
    gamma: float
    auxiliary_losses: tuple[Callable, ...] = ()
    advantage_estimator: Callable = group_relative_advantage_estimator

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentGRPOState, PyTree]:
        network_key, carry_key = jax.random.split(key)

        carry = self.network.initialize_carry(carry_key, (*timestep.reward.shape, 1))
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=1.0,
        )

        state = RecurrentGRPOState(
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
            done=sequence.done,
            carry=carry,
            temperature=temperature,
        )
        action, log_prob = dist.sample_and_log_prob(seed=key)

        aux = {"log_prob": remove_time_axis(log_prob)}
        return state, carry, remove_time_axis(action), aux

    def update(
        self, state: RecurrentGRPOState, key: Key, trajectory: Trajectory
    ) -> RecurrentGRPOState:
        num_steps, num_envs = trajectory.rewards.shape

        def loss_fn(
            params: PyTree,
            observations: PyTree,
            dones: Array,
            actions: Array,
            aux: PyTree,
            carry: PyTree,
        ) -> tuple[Array, tuple]:
            advantages = aux["advantages"]
            episode_mask = aux["episode_mask"]

            (_, dist), variables = self.network.apply(
                params,
                observations,
                done=dones,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )

            log_probs = dist.log_prob(actions)
            entropy = (dist.entropy() * episode_mask).sum() / jnp.maximum(
                episode_mask.sum(), 1.0
            )
            ratio = jnp.exp(log_probs - aux["log_prob"])
            approximate_kl = (
                (aux["log_prob"] - log_probs) * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)
            clip_fraction = (
                (jnp.abs(ratio - 1.0) > self.clip_coefficient).astype(jnp.float32)
                * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)
            actor_loss = -(
                jnp.minimum(
                    ratio * advantages,
                    jnp.clip(
                        ratio,
                        1.0 - self.clip_coefficient,
                        1.0 + self.clip_coefficient,
                    )
                    * advantages,
                )
                * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)

            log_ratio = aux["reference_log_prob"] - log_probs
            reference_kl = (
                (jnp.exp(log_ratio) - log_ratio - 1.0) * episode_mask
            ).sum() / jnp.maximum(episode_mask.sum(), 1.0)

            loss = actor_loss + self.kl_coefficient * reference_kl

            def apply(params: PyTree) -> PyTree:
                _, dist = self.network.apply(
                    params,
                    observations,
                    done=dones,
                    carry=carry,
                    temperature=1.0,
                )
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    observations=observations,
                    actions=actions,
                    aux=aux,
                    dones=dones,
                    dist=dist,
                    carry=carry,
                    variables=variables,
                )
            return loss, (
                variables,
                actor_loss,
                reference_kl,
                entropy,
                approximate_kl,
                clip_fraction,
            )

        advantages, episode_mask = self.advantage_estimator(
            trajectory, self.gamma, self.group_size
        )

        def reference_fn(chunk):
            observations, dones, actions, carry = chunk
            _, reference = self.network.apply(
                state.reference_params,
                observations,
                done=dones,
                carry=carry,
                temperature=1.0,
            )
            return reference.log_prob(actions)

        chunks = jax.tree.map(
            lambda leaf: leaf.reshape(self.num_minibatches, -1, *leaf.shape[1:]),
            (
                *jax.tree.map(
                    lambda x: jnp.swapaxes(x, 0, 1),
                    (trajectory.observations, trajectory.dones, trajectory.actions),
                ),
                trajectory.initial_carry,
            ),
        )
        reference_log_prob = jax.lax.map(reference_fn, chunks)
        _, _, *rest = reference_log_prob.shape
        reference_log_prob = reference_log_prob.reshape(-1, *rest)

        batch = jax.tree.map(
            lambda leaf: leaf.reshape(
                leaf.shape[0], -1, self.num_minibatches, *leaf.shape[2:]
            ),
            (
                trajectory.observations,
                trajectory.dones,
                trajectory.actions,
                {
                    **trajectory.aux,
                    "advantages": advantages,
                    "episode_mask": episode_mask,
                    "reference_log_prob": jnp.swapaxes(reference_log_prob, 0, 1),
                },
            ),
        )
        initial_carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.num_minibatches, *leaf.shape[1:]),
            trajectory.initial_carry,
        )

        def minibatch_fn(
            state: RecurrentGRPOState, indices: Array
        ) -> tuple[RecurrentGRPOState, tuple]:
            observations, dones, actions, aux = jax.tree.map(
                lambda leaf: jax.vmap(
                    lambda block, index: block[:, index], in_axes=(1, 0)
                )(leaf, indices),
                batch,
            )
            carry = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                initial_carry,
            )
            advantages = aux["advantages"]
            episode_mask = aux["episode_mask"]
            advantage = (advantages * episode_mask).sum() / jnp.maximum(
                episode_mask.sum(), 1.0
            )

            (_, outputs), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, observations, dones, actions, aux, carry)
            (
                variables,
                actor_loss,
                reference_kl,
                entropy,
                approximate_kl,
                clip_fraction,
            ) = outputs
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
            minibatch_indices = permute(
                key, num_envs // self.num_minibatches, self.num_minibatches
            )
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)

            return state, None

        keys = jax.random.split(key, self.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
