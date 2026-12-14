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

from .action_value_estimators import soft_td_lambda


@struct.dataclass(frozen=True)
class REPPOState:
    params: PyTree
    actor_target_params: PyTree
    critic_params: PyTree
    alpha_params: PyTree
    lagrangian_params: PyTree
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    alpha_optimizer_state: optax.OptState
    lagrangian_optimizer_state: optax.OptState


@dataclass
class REPPO:
    actor: nn.Module
    critic: nn.Module
    alpha: nn.Module
    lagrangian: nn.Module
    actor_optimizer: optax.GradientTransformation
    critic_optimizer: optax.GradientTransformation
    alpha_optimizer: optax.GradientTransformation
    lagrangian_optimizer: optax.GradientTransformation
    num_minibatches: int
    update_epochs: int
    gamma: float
    td_lambda: float
    target_kl: float
    target_entropy_scale: float
    num_kl_samples: int
    vmin: float
    vmax: float
    num_bins: int
    action_dim: int
    auxiliary_losses: tuple[Callable, ...] = ()
    action_value_estimator: Callable = soft_td_lambda

    @property
    def support(self):
        return jnp.linspace(self.vmin, self.vmax, self.num_bins + 1)

    @property
    def bin_centers(self):
        half_width = (self.vmax - self.vmin) / (2 * self.num_bins)
        return jnp.linspace(
            self.vmin + half_width, self.vmax - half_width, self.num_bins
        )

    @property
    def sigma(self):
        return 0.75 * (self.vmax - self.vmin) / self.num_bins


    @property
    def network(self) -> nn.Module:
        return self.actor

    def init(self, key: Key, timestep: Timestep) -> tuple[REPPOState, PyTree]:
        actor_key, critic_key, alpha_key, lagrangian_key = jax.random.split(key, 4)

        actor_params = self.actor.init(actor_key, timestep.obs, temperature=1.0)
        action = self.actor.apply(actor_params, timestep.obs, temperature=1.0).sample(
            seed=jax.random.fold_in(actor_key, 1)
        )
        critic_params = self.critic.init(critic_key, timestep.obs, action)
        alpha_params = self.alpha.init(alpha_key)
        lagrangian_params = self.lagrangian.init(lagrangian_key)

        state = REPPOState(
            params=actor_params,
            actor_target_params=actor_params,
            critic_params=critic_params,
            alpha_params=alpha_params,
            lagrangian_params=lagrangian_params,
            actor_optimizer_state=self.actor_optimizer.init(actor_params["params"]),
            critic_optimizer_state=self.critic_optimizer.init(critic_params["params"]),
            alpha_optimizer_state=self.alpha_optimizer.init(alpha_params["params"]),
            lagrangian_optimizer_state=self.lagrangian_optimizer.init(
                lagrangian_params["params"]
            ),
        )

        return state, None

    def step(
        self,
        state: REPPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[REPPOState, PyTree, Array, PyTree]:
        dist = self.actor.apply(state.params, timestep.obs, temperature=temperature)
        action = dist.sample(seed=key)
        return state, carry, action, {}

    def update(
        self, state: REPPOState, key: Key, trajectory: Trajectory
    ) -> REPPOState:
        def bootstrap(
            state: REPPOState, trajectory: Trajectory, key: Key
        ) -> tuple[Array, Array]:
            def bootstrap_fn(
                obs: PyTree, reward: Array, terminated: Array, key: Key
            ) -> tuple[Array, Array]:
                next_dist = self.actor.apply(state.params, obs, temperature=1.0)
                next_action, next_log_prob = next_dist.sample_and_log_prob(seed=key)
                next_critic_logits = self.critic.apply(
                    state.critic_params, obs, next_action
                )
                next_value = jnp.sum(
                    jax.nn.softmax(next_critic_logits, axis=-1) * self.bin_centers,
                    axis=-1,
                )
                alpha = jnp.exp(self.alpha.apply(state.alpha_params))
                soft_reward = reward - self.gamma * (
                    1.0 - terminated
                ) * alpha * next_log_prob
                return soft_reward, next_value

            num_steps, *_ = trajectory.rewards.shape
            keys = jax.random.split(key, num_steps)
            return jax.vmap(bootstrap_fn)(
                trajectory.next_observations,
                trajectory.rewards,
                trajectory.terminations,
                keys,
            )

        def critic_loss_fn(
            critic_params: PyTree,
            observations: PyTree,
            actions: Array,
            truncations: Array,
            aux: PyTree,
        ) -> tuple[Array, tuple[PyTree, Array]]:
            logits, variables = self.critic.apply(
                critic_params,
                observations,
                actions,
                mutable=True,
            )

            target = jnp.clip(aux["target_values"], self.vmin, self.vmax)
            cdf = jax.scipy.special.erf(
                (self.support - target[..., None]) / (jnp.sqrt(2) * self.sigma)
            )
            probs = jnp.diff(cdf, axis=-1)
            target_probs = probs / probs.sum(axis=-1, keepdims=True)

            loss = optax.softmax_cross_entropy(logits, target_probs)
            loss = (loss * (1.0 - truncations)).mean()

            q_value = jnp.sum(
                jax.nn.softmax(logits, axis=-1) * self.bin_centers, axis=-1
            )
            return loss, (variables, q_value)

        def actor_loss_fn(
            params: PyTree,
            state: REPPOState,
            observations: PyTree,
            actions: Array,
            aux: PyTree,
            key: Key,
        ) -> tuple[Array, tuple[PyTree, Array, Array]]:
            action_key, kl_key = jax.random.split(key)
            alpha = jax.lax.stop_gradient(jnp.exp(self.alpha.apply(state.alpha_params)))
            lagrangian = jax.lax.stop_gradient(
                jnp.exp(self.lagrangian.apply(state.lagrangian_params))
            )

            dist, variables = self.actor.apply(
                params,
                observations,
                temperature=1.0,
                mutable=True,
            )
            action, log_prob = dist.sample_and_log_prob(seed=action_key)

            logits = self.critic.apply(state.critic_params, observations, action)
            q_value = jnp.sum(
                jax.nn.softmax(logits, axis=-1) * self.bin_centers, axis=-1
            )

            target_dist = self.actor.apply(
                state.actor_target_params, observations, temperature=1.0
            )
            target_actions = target_dist.sample(
                seed=kl_key, sample_shape=(self.num_kl_samples,)
            )
            target_actions = jnp.clip(target_actions, -1.0 + 1e-4, 1.0 - 1e-4)
            target_log_prob = target_dist.log_prob(target_actions).mean(axis=0)
            actor_log_prob = dist.log_prob(target_actions).mean(axis=0)
            kl = target_log_prob - actor_log_prob

            pathwise_loss = alpha * log_prob - q_value
            kl_loss = kl * lagrangian
            actor_loss = jnp.where(kl < self.target_kl, pathwise_loss, kl_loss)

            loss = actor_loss.mean()

            def apply(params: PyTree) -> PyTree:
                return self.actor.apply(params, observations, temperature=1.0)

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    observations=observations,
                    actions=actions,
                    aux=aux,
                    dist=dist,
                    variables=variables,
                )
            return loss, (variables, log_prob, kl)

        def alpha_loss_fn(
            alpha_params: PyTree, log_prob: Array
        ) -> tuple[Array, PyTree]:
            log_alpha, variables = self.alpha.apply(alpha_params, mutable=True)
            alpha = jnp.exp(log_alpha)
            target_entropy = (
                self.action_dim * self.target_entropy_scale - log_prob
            )
            loss = (alpha * jax.lax.stop_gradient(target_entropy)).mean()
            return loss, variables

        def lagrangian_loss_fn(
            lagrangian_params: PyTree, kl: Array
        ) -> tuple[Array, PyTree]:
            log_lagrangian, variables = self.lagrangian.apply(
                lagrangian_params, mutable=True
            )
            loss = -(log_lagrangian * (kl - self.target_kl)).mean()
            return loss, variables

        num_steps, num_envs = trajectory.rewards.shape
        batch_size = num_steps * num_envs

        state = state.replace(actor_target_params=state.params)

        bootstrap_key, key = jax.random.split(key)
        soft_reward, value = bootstrap(state, trajectory, bootstrap_key)
        trajectory = trajectory.replace(
            aux={**trajectory.aux, "soft_reward": soft_reward, "value": value}
        )

        target_values = self.action_value_estimator(
            trajectory, self.gamma, self.td_lambda
        )
        batch = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1).reshape(
                -1, self.num_minibatches, *x.shape[2:]
            ),
            (
                trajectory.observations,
                trajectory.actions,
                trajectory.truncations,
                {**trajectory.aux, "target_values": target_values},
            ),
        )

        def minibatch_fn(
            state: REPPOState, x: tuple[Array, Key]
        ) -> tuple[REPPOState, None]:
            indices, key = x
            observations, actions, truncations, aux = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                batch,
            )

            (critic_loss, (variables, q_value)), grads = jax.value_and_grad(
                critic_loss_fn, has_aux=True, allow_int=True
            )(state.critic_params, observations, actions, truncations, aux)
            updates, critic_optimizer_state = self.critic_optimizer.update(
                grads["params"],
                state.critic_optimizer_state,
                state.critic_params["params"],
            )
            variables = {
                name: variables.get(name, value)
                for name, value in state.critic_params.items()
            }
            state = state.replace(
                critic_params={
                    **variables,
                    "params": optax.apply_updates(
                        state.critic_params["params"], updates
                    ),
                },
                critic_optimizer_state=critic_optimizer_state,
            )

            (actor_loss, (variables, log_prob, kl)), grads = jax.value_and_grad(
                actor_loss_fn, has_aux=True, allow_int=True
            )(state.params, state, observations, actions, aux, key)
            updates, actor_optimizer_state = self.actor_optimizer.update(
                grads["params"], state.actor_optimizer_state, state.params["params"]
            )
            variables = {
                name: variables.get(name, value) for name, value in state.params.items()
            }
            state = state.replace(
                params={
                    **variables,
                    "params": optax.apply_updates(state.params["params"], updates),
                },
                actor_optimizer_state=actor_optimizer_state,
            )

            (alpha_loss, variables), grads = jax.value_and_grad(
                alpha_loss_fn, has_aux=True, allow_int=True
            )(state.alpha_params, jax.lax.stop_gradient(log_prob))
            updates, alpha_optimizer_state = self.alpha_optimizer.update(
                grads["params"],
                state.alpha_optimizer_state,
                state.alpha_params["params"],
            )
            variables = {
                name: variables.get(name, value)
                for name, value in state.alpha_params.items()
            }
            state = state.replace(
                alpha_params={
                    **variables,
                    "params": optax.apply_updates(
                        state.alpha_params["params"], updates
                    ),
                },
                alpha_optimizer_state=alpha_optimizer_state,
            )

            (lagrangian_loss, variables), grads = jax.value_and_grad(
                lagrangian_loss_fn, has_aux=True, allow_int=True
            )(state.lagrangian_params, jax.lax.stop_gradient(kl))
            updates, lagrangian_optimizer_state = self.lagrangian_optimizer.update(
                grads["params"],
                state.lagrangian_optimizer_state,
                state.lagrangian_params["params"],
            )
            variables = {
                name: variables.get(name, value)
                for name, value in state.lagrangian_params.items()
            }
            state = state.replace(
                lagrangian_params={
                    **variables,
                    "params": optax.apply_updates(
                        state.lagrangian_params["params"], updates
                    ),
                },
                lagrangian_optimizer_state=lagrangian_optimizer_state,
            )

            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/entropy": -log_prob.mean(),
                    "actor/kl": kl.mean(),
                    "critic/loss": critic_loss,
                    "critic/q_value": q_value.mean(),
                    "alpha/loss": alpha_loss,
                    "alpha/value": jnp.exp(self.alpha.apply(state.alpha_params)),
                    "lagrangian/loss": lagrangian_loss,
                    "lagrangian/value": jnp.exp(
                        self.lagrangian.apply(state.lagrangian_params)
                    ),
                }
            )
            return state, None

        def epoch_fn(state, key):
            permutation_key, minibatch_key = jax.random.split(key)
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(permutation_key, batch_size // self.num_minibatches),
                self.num_minibatches,
            ).T
            minibatch_keys = jax.random.split(minibatch_key, self.num_minibatches)

            state, _ = jax.lax.scan(
                minibatch_fn, state, (minibatch_indices, minibatch_keys)
            )

            return state, None

        keys = jax.random.split(key, self.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
