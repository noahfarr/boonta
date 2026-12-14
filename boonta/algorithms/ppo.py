from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta import Timestep, Trajectory
from boonta.utils import remove_feature_axis
from boonta.utils.typing import Array, Key, PyTree

from boonta.target_estimators import generalized_advantage_estimator


@struct.dataclass(frozen=True)
class PPOState:
    params: PyTree
    optimizer_state: optax.OptState


@dataclass
class PPO:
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

    def init(self, key: Key, timestep: Timestep) -> tuple[PPOState, PyTree]:
        params = self.network.init(key, timestep.obs, temperature=1.0)
        optimizer_state = self.optimizer.init(params["params"])

        state = PPOState(
            params=params,
            optimizer_state=optimizer_state,
        )

        return state, None

    def step(
        self,
        state: PPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[PPOState, PyTree, Array, PyTree]:
        dist, value = self.network.apply(
            state.params, timestep.obs, temperature=temperature
        )
        action, log_prob = dist.sample_and_log_prob(seed=key)
        return (
            state,
            carry,
            action,
            {"log_prob": log_prob, "value": remove_feature_axis(value)},
        )

    def update(self, state: PPOState, key: Key, trajectory: Trajectory) -> PPOState:
        def loss_fn(
            params: PyTree, observations: PyTree, actions: Array, aux: PyTree
        ) -> tuple[Array, tuple]:
            advantages = aux["advantages"]
            returns = aux["returns"]

            (dist, value), variables = self.network.apply(
                params,
                observations,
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

            value = remove_feature_axis(value)
            critic_loss = 0.5 * ((value - returns) ** 2)
            if self.clip_value_loss:
                clipped_value = aux["value"] + jnp.clip(
                    value - aux["value"],
                    -self.clip_coefficient,
                    self.clip_coefficient,
                )
                clipped_critic_loss = 0.5 * ((clipped_value - returns) ** 2)
                critic_loss = jnp.maximum(critic_loss, clipped_critic_loss)
            critic_loss = critic_loss.mean()

            loss = (
                actor_loss
                - self.entropy_coefficient * entropy
                + self.value_coefficient * critic_loss
            )

            def apply(params: PyTree) -> PyTree:
                dist, _ = self.network.apply(params, observations, temperature=1.0)
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    observations=observations,
                    actions=actions,
                    aux=aux,
                    dist=dist,
                    value=value,
                    variables=variables,
                )
            return loss, (
                variables,
                actor_loss,
                critic_loss,
                entropy,
                approximate_kl,
                clip_fraction,
                value,
            )

        def minibatch_fn(state: PPOState, indices: Array) -> tuple[PPOState, None]:
            observations, actions, aux = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                batch,
            )
            returns = aux["returns"]
            advantages = aux["advantages"]

            (_, outputs), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, observations, actions, aux)
            (
                variables,
                actor_loss,
                critic_loss,
                entropy,
                approximate_kl,
                clip_fraction,
                value,
            ) = outputs
            explained_variance = 1 - jnp.var(returns - value) / (
                jnp.var(returns) + 1e-8
            )
            logs = {
                "actor/loss": actor_loss,
                "actor/entropy": entropy,
                "actor/approximate_kl": approximate_kl,
                "actor/clip_fraction": clip_fraction,
                "actor/advantage": advantages.mean(),
                "critic/loss": critic_loss,
                "critic/explained_variance": explained_variance,
                "critic/value": value.mean(),
            }
            lox.log(logs)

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

        def epoch_fn(state: PPOState, key: Key) -> tuple[PPOState, None]:
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(key, batch_size // self.num_minibatches),
                self.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)
            return state, None

        num_steps, num_envs, *_ = trajectory.rewards.shape
        batch_size = num_steps * num_envs

        _, value = self.network.apply(
            state.params, trajectory.timestep.obs, temperature=1.0
        )
        value = remove_feature_axis(value)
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
            lambda x: jnp.swapaxes(x, 0, 1).reshape(
                -1, self.num_minibatches, *x.shape[2:]
            ),
            (
                trajectory.observations,
                trajectory.actions,
                {**trajectory.aux, "advantages": advantages, "returns": returns},
            ),
        )

        keys = jax.random.split(key, self.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
