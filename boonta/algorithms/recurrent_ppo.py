from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import (Timestep, Trajectory, remove_feature_axis,
                          remove_time_axis)
from boonta.utils.typing import Array, Key, PyTree

from .advantage_estimators import generalized_advantage_estimator


@struct.dataclass(frozen=True)
class RecurrentPPOState:
    params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentPPO:
    network: nn.Module
    optimizer: optax.GradientTransformation
    num_minibatches: int
    update_epochs: int
    clip_coefficient: float
    clip_value_loss: bool
    entropy_coefficient: float
    value_coefficient: float
    gamma: float
    gae_lambda: float
    normalize_advantage: bool = False
    auxiliary_losses: tuple[Callable, ...] = ()
    advantage_estimator: Callable = generalized_advantage_estimator

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentPPOState, PyTree]:
        network_key, carry_key = jax.random.split(key)

        carry = self.network.initialize_carry(
            carry_key, (*timestep.reward.shape, 1)
        )
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=1.0,
        )
        optimizer_state = self.optimizer.init(params["params"])

        state = RecurrentPPOState(
            params=params,
            optimizer_state=optimizer_state,
        )

        return state, carry

    def step(
        self,
        state: RecurrentPPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[RecurrentPPOState, PyTree, Array, PyTree]:
        sequence = timestep.to_sequence()
        carry, (dist, values) = self.network.apply(
            state.params,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=temperature,
        )
        action, log_prob = dist.sample_and_log_prob(seed=key)
        action = remove_time_axis(action)
        log_prob = remove_time_axis(log_prob)
        value = remove_time_axis(remove_feature_axis(values))

        aux = {"log_prob": log_prob, "value": value}
        return state, carry, action, aux

    def update(
        self, state: RecurrentPPOState, key: Key, trajectory: Trajectory
    ) -> RecurrentPPOState:
        def loss_fn(
            params: PyTree,
            observations: PyTree,
            dones: Array,
            actions: Array,
            aux: PyTree,
            carry: PyTree,
        ) -> tuple[Array, tuple]:
            advantages = aux["advantages"]
            returns = aux["returns"]

            (_, (dist, values)), variables = self.network.apply(
                params,
                observations,
                done=dones,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )

            log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratio = jnp.exp(log_probs - aux["log_prob"])
            approximate_kl = jnp.mean(aux["log_prob"] - log_probs)
            clip_fraction = jnp.mean(
                (jnp.abs(ratio - 1.0) > self.clip_coefficient).astype(jnp.float32)
            )
            actor_loss = -jnp.minimum(
                ratio * advantages,
                jnp.clip(
                    ratio,
                    1.0 - self.clip_coefficient,
                    1.0 + self.clip_coefficient,
                )
                * advantages,
            ).mean()

            values = remove_feature_axis(values)
            critic_loss = 0.5 * ((values - returns) ** 2)
            if self.clip_value_loss:
                clipped_values = aux["value"] + jnp.clip(
                    values - aux["value"],
                    -self.clip_coefficient,
                    self.clip_coefficient,
                )
                clipped_critic_loss = 0.5 * ((clipped_values - returns) ** 2)
                critic_loss = jnp.maximum(critic_loss, clipped_critic_loss)
            critic_loss = critic_loss.mean()

            loss = (
                actor_loss
                - self.entropy_coefficient * entropy
                + self.value_coefficient * critic_loss
            )

            def apply(params: PyTree) -> PyTree:
                _, (dist, _) = self.network.apply(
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
                    value=values,
                    carry=carry,
                    variables=variables,
                )
            return loss, (
                variables,
                actor_loss,
                critic_loss,
                entropy,
                approximate_kl,
                clip_fraction,
                values,
            )

        num_steps, num_envs, *_ = trajectory.rewards.shape

        sequence = trajectory.timestep.to_sequence()
        _, (_, values) = self.network.apply(
            state.params,
            sequence.obs,
            done=sequence.done,
            carry=trajectory.carry,
            temperature=1.0,
        )
        value = remove_time_axis(remove_feature_axis(values))
        advantages, returns = self.advantage_estimator(
            trajectory,
            trajectory.aux["value"],
            value,
            self.gamma,
            self.gae_lambda,
        )
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch = jax.tree.map(
            lambda leaf: leaf.reshape(
                leaf.shape[0], -1, self.num_minibatches, *leaf.shape[2:]
            ),
            (
                trajectory.observations,
                trajectory.dones,
                trajectory.actions,
                {**trajectory.aux, "advantages": advantages, "returns": returns},
            ),
        )
        initial_carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.num_minibatches, *leaf.shape[1:]),
            trajectory.initial_carry,
        )

        def minibatch_fn(
            state: RecurrentPPOState, indices: Array
        ) -> tuple[RecurrentPPOState, None]:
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
            returns = aux["returns"]
            advantages = aux["advantages"]

            (_, outputs), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, observations, dones, actions, aux, carry)
            (
                variables,
                actor_loss,
                critic_loss,
                entropy,
                approximate_kl,
                clip_fraction,
                values,
            ) = outputs
            explained_variance = 1 - jnp.var(returns - values) / (
                jnp.var(returns) + 1e-8
            )
            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/entropy": entropy,
                    "actor/approximate_kl": approximate_kl,
                    "actor/clip_fraction": clip_fraction,
                    "actor/advantage": advantages.mean(),
                    "critic/loss": critic_loss,
                    "critic/explained_variance": explained_variance,
                    "critic/value": values.mean(),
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

            state = state.replace(params=params, optimizer_state=optimizer_state)
            return state, None

        def epoch_fn(
            state: RecurrentPPOState, key: Key
        ) -> tuple[RecurrentPPOState, None]:
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(key, num_envs // self.num_minibatches),
                self.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)

            return state, None

        keys = jax.random.split(key, self.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
