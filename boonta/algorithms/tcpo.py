from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import Timestep, Transition, canonicalize_dtype
from boonta.utils.typing import Array, Key, PyTree

from .action_value_estimators import soft_td_lambda


@struct.dataclass(frozen=True)
class TCPOConfig:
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
    cost_vmax: float
    budget: float
    price_rate: float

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
    def cost_support(self):
        return jnp.linspace(0.0, self.cost_vmax, self.num_bins + 1)

    @property
    def cost_bin_centers(self):
        half_width = self.cost_vmax / (2 * self.num_bins)
        return jnp.linspace(half_width, self.cost_vmax - half_width, self.num_bins)

    @property
    def cost_sigma(self):
        return 0.75 * self.cost_vmax / self.num_bins


@struct.dataclass(frozen=True)
class TCPOState:
    step: Array
    params: PyTree
    actor_target_params: PyTree
    critic_params: PyTree
    alpha_params: PyTree
    lagrangian_params: PyTree
    cost_critic_params: PyTree
    price: Array
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    alpha_optimizer_state: optax.OptState
    lagrangian_optimizer_state: optax.OptState
    cost_critic_optimizer_state: optax.OptState


@dataclass
class TCPO:
    cfg: TCPOConfig
    actor: nn.Module
    critic: nn.Module
    alpha: nn.Module
    lagrangian: nn.Module
    actor_optimizer: optax.GradientTransformation
    critic_optimizer: optax.GradientTransformation
    alpha_optimizer: optax.GradientTransformation
    lagrangian_optimizer: optax.GradientTransformation
    cost_critic: nn.Module
    cost_critic_optimizer: optax.GradientTransformation
    cost: Callable[[Transition], Array] = lambda transitions: transitions.second.info["cost"]
    target_temperature: float = 0.0
    auxiliary_losses: tuple[Callable, ...] = ()
    action_value_estimator: Callable = soft_td_lambda

    def cost_value(self, cost_critic_params: PyTree, obs: PyTree, action: Array) -> Array:
        logits = self.cost_critic.apply(cost_critic_params, obs, action)
        return jnp.sum(jax.nn.softmax(logits, axis=-1) * self.cfg.cost_bin_centers, axis=-1)

    def init(self, key: Key, timestep: Timestep) -> tuple[TCPOState, PyTree]:
        actor_key, critic_key, alpha_key, lagrangian_key, cost_key = jax.random.split(key, 5)

        actor_params = self.actor.init(actor_key, timestep.obs, temperature=1.0)
        critic_params = self.critic.init(critic_key, timestep.obs, timestep.action)
        alpha_params = self.alpha.init(alpha_key)
        lagrangian_params = self.lagrangian.init(lagrangian_key)
        cost_critic_params = self.cost_critic.init(cost_key, timestep.obs, timestep.action)

        state = TCPOState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=actor_params,
            actor_target_params=actor_params,
            critic_params=critic_params,
            alpha_params=alpha_params,
            lagrangian_params=lagrangian_params,
            cost_critic_params=cost_critic_params,
            price=jnp.float32(0.0),
            actor_optimizer_state=self.actor_optimizer.init(actor_params["params"]),
            critic_optimizer_state=self.critic_optimizer.init(critic_params["params"]),
            alpha_optimizer_state=self.alpha_optimizer.init(alpha_params["params"]),
            lagrangian_optimizer_state=self.lagrangian_optimizer.init(
                lagrangian_params["params"]
            ),
            cost_critic_optimizer_state=self.cost_critic_optimizer.init(
                cost_critic_params["params"]
            ),
        )

        return state, None

    def step(
        self,
        state: TCPOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[TCPOState, PyTree, Array, PyTree]:
        dist = self.actor.apply(state.params, timestep.obs, temperature=temperature)
        action = dist.sample(seed=key)
        return state, carry, action, {}

    def update(
        self, state: TCPOState, key: Key, transitions: Transition
    ) -> TCPOState:
        def bootstrap(
            state: TCPOState, transitions: Transition, key: Key
        ) -> tuple[Array, Array, Array]:
            def bootstrap_fn(timestep: Timestep, key: Key) -> tuple[Array, Array, Array]:
                key, target_key = jax.random.split(key)
                next_dist = self.actor.apply(
                    state.params, timestep.obs, temperature=1.0
                )
                next_action, next_log_prob = next_dist.sample_and_log_prob(seed=key)
                next_critic_logits = self.critic.apply(
                    state.critic_params, timestep.obs, next_action
                )
                next_value = jnp.sum(
                    jax.nn.softmax(next_critic_logits, axis=-1) * self.cfg.bin_centers,
                    axis=-1,
                )
                alpha = jnp.exp(self.alpha.apply(state.alpha_params))
                soft_reward = timestep.reward - self.cfg.gamma * (
                    1.0 - timestep.terminated
                ) * alpha * next_log_prob
                next_target = self.actor.apply(
                    state.params, timestep.obs, temperature=self.target_temperature
                ).sample(seed=target_key)
                next_cost = self.cost_value(state.cost_critic_params, timestep.obs, next_target)
                return soft_reward, next_value, next_cost

            num_steps, *_ = transitions.second.reward.shape
            keys = jax.random.split(key, num_steps)
            return jax.vmap(bootstrap_fn)(transitions.second, keys)

        def critic_loss_fn(
            critic_params: PyTree, transitions: Transition
        ) -> tuple[Array, tuple[PyTree, Array]]:
            logits, variables = self.critic.apply(
                critic_params,
                transitions.first.obs,
                transitions.second.action,
                mutable=True,
            )

            target = jnp.clip(
                transitions.aux["target_values"], self.cfg.vmin, self.cfg.vmax
            )
            cdf = jax.scipy.special.erf(
                (self.cfg.support - target[..., None]) / (jnp.sqrt(2) * self.cfg.sigma)
            )
            probs = jnp.diff(cdf, axis=-1)
            target_probs = probs / probs.sum(axis=-1, keepdims=True)

            loss = optax.softmax_cross_entropy(logits, target_probs)
            loss = (loss * (1.0 - transitions.second.truncated)).mean()

            q_value = jnp.sum(
                jax.nn.softmax(logits, axis=-1) * self.cfg.bin_centers, axis=-1
            )
            return loss, (variables, q_value)

        def cost_critic_loss_fn(
            cost_critic_params: PyTree, transitions: Transition
        ) -> tuple[Array, tuple[PyTree, Array]]:
            logits, variables = self.cost_critic.apply(
                cost_critic_params,
                transitions.first.obs,
                transitions.second.action,
                mutable=True,
            )
            target = jnp.clip(transitions.aux["cost_targets"], 0.0, self.cfg.cost_vmax)
            cdf = jax.scipy.special.erf(
                (self.cfg.cost_support - target[..., None])
                / (jnp.sqrt(2) * self.cfg.cost_sigma)
            )
            probs = jnp.diff(cdf, axis=-1)
            target_probs = probs / probs.sum(axis=-1, keepdims=True)
            loss = optax.softmax_cross_entropy(logits, target_probs)
            loss = (loss * (1.0 - transitions.second.truncated)).mean()
            cost_value = jnp.sum(
                jax.nn.softmax(logits, axis=-1) * self.cfg.cost_bin_centers, axis=-1
            )
            return loss, (variables, cost_value)

        def actor_loss_fn(
            params: PyTree, state: TCPOState, transitions: Transition, key: Key
        ) -> tuple[Array, tuple[PyTree, Array, Array]]:
            action_key, kl_key, target_key = jax.random.split(key, 3)
            alpha = jax.lax.stop_gradient(jnp.exp(self.alpha.apply(state.alpha_params)))
            lagrangian = jax.lax.stop_gradient(
                jnp.exp(self.lagrangian.apply(state.lagrangian_params))
            )

            dist, variables = self.actor.apply(
                params,
                transitions.first.obs,
                temperature=1.0,
                mutable=True,
            )
            action, log_prob = dist.sample_and_log_prob(seed=action_key)

            logits = self.critic.apply(
                state.critic_params, transitions.first.obs, action
            )
            q_value = jnp.sum(
                jax.nn.softmax(logits, axis=-1) * self.cfg.bin_centers, axis=-1
            )

            target_dist = self.actor.apply(
                state.actor_target_params, transitions.first.obs, temperature=1.0
            )
            target_actions = target_dist.sample(
                seed=kl_key, sample_shape=(self.cfg.num_kl_samples,)
            )
            target_actions = jnp.clip(target_actions, -1.0 + 1e-4, 1.0 - 1e-4)
            target_log_prob = target_dist.log_prob(target_actions).mean(axis=0)
            actor_log_prob = dist.log_prob(target_actions).mean(axis=0)
            kl = target_log_prob - actor_log_prob

            target_action = self.actor.apply(
                params, transitions.first.obs, temperature=self.target_temperature
            ).sample(seed=target_key)
            cost_value = self.cost_value(
                state.cost_critic_params, transitions.first.obs, target_action
            )
            pathwise_loss = alpha * log_prob + (state.price * cost_value - q_value) / (
                1.0 + state.price
            )
            kl_loss = kl * lagrangian
            actor_loss = jnp.where(kl < self.cfg.target_kl, pathwise_loss, kl_loss)

            loss = actor_loss.mean()

            def apply(params: PyTree, temperature: float) -> PyTree:
                return self.actor.apply(
                    params, transitions.first.obs, temperature=temperature
                )

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + jnp.mean(auxiliary_loss(
                    params=params,
                    apply=apply,
                    transitions=transitions,
                    dist=dist,
                    variables=variables,
                ))
            return loss, (variables, log_prob, kl)

        def alpha_loss_fn(
            alpha_params: PyTree, log_prob: Array
        ) -> tuple[Array, PyTree]:
            log_alpha, variables = self.alpha.apply(alpha_params, mutable=True)
            alpha = jnp.exp(log_alpha)
            target_entropy = (
                self.cfg.action_dim * self.cfg.target_entropy_scale - log_prob
            )
            loss = (alpha * jax.lax.stop_gradient(target_entropy)).mean()
            return loss, variables

        def lagrangian_loss_fn(
            lagrangian_params: PyTree, kl: Array
        ) -> tuple[Array, PyTree]:
            log_lagrangian, variables = self.lagrangian.apply(
                lagrangian_params, mutable=True
            )
            loss = -(log_lagrangian * (kl - self.cfg.target_kl)).mean()
            return loss, variables

        num_steps, num_envs, *_ = transitions.second.reward.shape
        batch_size = num_steps * num_envs

        state = state.replace(actor_target_params=state.params)

        bootstrap_key, spend_key, key = jax.random.split(key, 3)
        soft_reward, value, next_cost = bootstrap(state, transitions, bootstrap_key)
        costs = self.cost(transitions)
        cost_targets = costs + self.cfg.gamma * (
            1.0 - transitions.second.terminated
        ) * next_cost
        target_action = self.actor.apply(
            state.params, transitions.first.obs, temperature=self.target_temperature
        ).sample(seed=spend_key)
        spent = (1.0 - self.cfg.gamma) * jnp.mean(
            self.cost_value(state.cost_critic_params, transitions.first.obs, target_action)
        )
        price = jnp.maximum(0.0, state.price + self.cfg.price_rate * (spent - self.cfg.budget))
        lox.log(
            {
                "tcpo/price": state.price,
                "tcpo/target_cost": spent,
                "tcpo/behaviour_cost": jnp.mean(costs),
            }
        )
        transitions = transitions.replace(
            aux={
                **transitions.aux,
                "soft_reward": soft_reward,
                "value": value,
                "cost_targets": cost_targets,
            }
        )

        target_values = self.action_value_estimator(
            transitions, self.cfg.gamma, self.cfg.td_lambda
        )
        transitions = transitions.replace(
            aux={**transitions.aux, "target_values": target_values}
        )
        transitions = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1).reshape(
                -1, self.cfg.num_minibatches, *x.shape[2:]
            ),
            transitions,
        )

        def minibatch_fn(
            state: TCPOState, x: tuple[Array, Key]
        ) -> tuple[TCPOState, None]:
            indices, key = x
            minibatch = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                transitions,
            )

            (critic_loss, (variables, q_value)), grads = jax.value_and_grad(
                critic_loss_fn, has_aux=True, allow_int=True
            )(state.critic_params, minibatch)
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

            (cost_critic_loss, (variables, cost_value)), grads = jax.value_and_grad(
                cost_critic_loss_fn, has_aux=True, allow_int=True
            )(state.cost_critic_params, minibatch)
            updates, cost_critic_optimizer_state = self.cost_critic_optimizer.update(
                grads["params"],
                state.cost_critic_optimizer_state,
                state.cost_critic_params["params"],
            )
            variables = {
                name: variables.get(name, value)
                for name, value in state.cost_critic_params.items()
            }
            state = state.replace(
                cost_critic_params={
                    **variables,
                    "params": optax.apply_updates(
                        state.cost_critic_params["params"], updates
                    ),
                },
                cost_critic_optimizer_state=cost_critic_optimizer_state,
            )

            (actor_loss, (variables, log_prob, kl)), grads = jax.value_and_grad(
                actor_loss_fn, has_aux=True, allow_int=True
            )(state.params, state, minibatch, key)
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
                    "cost_critic/loss": cost_critic_loss,
                    "cost_critic/value": cost_value.mean(),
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
                jax.random.split(permutation_key, batch_size // self.cfg.num_minibatches),
                self.cfg.num_minibatches,
            ).T
            minibatch_keys = jax.random.split(minibatch_key, self.cfg.num_minibatches)

            state, _ = jax.lax.scan(
                minibatch_fn, state, (minibatch_indices, minibatch_keys)
            )

            return state, None

        keys = jax.random.split(key, self.cfg.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state.replace(price=price)
