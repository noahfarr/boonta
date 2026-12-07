from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import Timestep, Transition, canonicalize_dtype, flatten, remove_feature_axis
from boonta.utils.typing import Array, Key, PyTree

from .advantage_estimators import generalized_advantage_estimator
from .ppo import tally_gradients


@struct.dataclass(frozen=True)
class C3POConfig:
    num_minibatches: int
    update_epochs: int
    kl_target: float
    entropy_target: float
    value_coefficient: float
    gamma: float
    gae_lambda: float
    beta_lr: float = 0.05
    alpha_lr: float = 0.01
    beta_init: float = 1.0
    alpha_init: float = 0.01
    beta_min: float = 1e-3
    beta_max: float = 1e3
    alpha_min: float = 1e-5
    alpha_max: float = 1.0
    normalize_advantage: bool = False


@struct.dataclass(frozen=True)
class C3POState:
    step: Array
    params: PyTree
    optimizer_state: optax.OptState
    log_beta: Array
    log_alpha: Array


def divergence(old_logits: Array | None, log_probs: Array, old_log_probs: Array, dist) -> Array:
    if old_logits is None:
        log_ratio = log_probs - old_log_probs
        return jnp.exp(log_ratio) - 1.0 - log_ratio
    old = jax.nn.log_softmax(old_logits.astype(jnp.float32), axis=-1)
    new = jax.nn.log_softmax(dist.logits.astype(jnp.float32), axis=-1)
    terms = jnp.where(jnp.isfinite(old), jnp.exp(old) * (old - new), 0.0)
    return terms.sum(-1).reshape(log_probs.shape + (-1,)).sum(-1)


@dataclass
class C3PO:
    cfg: C3POConfig
    network: nn.Module
    optimizer: optax.GradientTransformation
    auxiliary_losses: tuple[Callable, ...] = ()
    advantage_estimator: Callable = generalized_advantage_estimator

    def init(self, key: Key, timestep: Timestep) -> tuple[C3POState, PyTree]:
        params = self.network.init(key, timestep.obs, temperature=1.0)
        state = C3POState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            optimizer_state=self.optimizer.init(params["params"]),
            log_beta=jnp.log(jnp.float32(self.cfg.beta_init)),
            log_alpha=jnp.log(jnp.float32(self.cfg.alpha_init)),
        )
        return state, None

    def step(
        self,
        state: C3POState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[C3POState, PyTree, Array, PyTree]:
        dist, value = self.network.apply(state.params, timestep.obs, temperature=temperature)
        action, log_prob = dist.sample_and_log_prob(seed=key)
        aux = {"log_prob": log_prob, "value": remove_feature_axis(value)}
        if hasattr(dist, "logits"):
            aux["logits"] = dist.logits
        return state, carry, action, aux

    def update(self, state: C3POState, key: Key, transitions: Transition) -> C3POState:
        def loss_fn(params: PyTree, transitions: Transition, beta: Array, alpha: Array) -> tuple[Array, tuple]:
            advantages = transitions.aux["advantages"]
            returns = transitions.aux["returns"]
            old_log_probs = transitions.aux["log_prob"]

            (dist, value), variables = self.network.apply(
                params, transitions.first.obs, temperature=1.0, mutable=True
            )
            log_probs = dist.log_prob(transitions.second.action)
            ratio = jnp.exp(log_probs - old_log_probs)
            kl = divergence(transitions.aux.get("logits"), log_probs, old_log_probs, dist).mean()
            entropy = dist.entropy().mean()

            actor_loss = -(ratio * advantages).mean()
            value = remove_feature_axis(value)
            critic_loss = 0.5 * ((value - returns) ** 2).mean()
            loss = actor_loss + beta * kl - alpha * entropy + self.cfg.value_coefficient * critic_loss

            def apply(params: PyTree) -> PyTree:
                dist, _ = self.network.apply(params, transitions.first.obs, temperature=1.0)
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    transitions=transitions,
                    dist=dist,
                    value=value,
                    variables=variables,
                )
            return loss, (variables, actor_loss, critic_loss, entropy, kl, value)

        def minibatch_fn(state: C3POState, indices: Array) -> tuple[C3POState, None]:
            minibatch = jax.tree.map(lambda leaf: jnp.take(leaf, indices, axis=0), transitions)
            returns = minibatch.aux["returns"]
            beta = jnp.exp(state.log_beta)
            alpha = jnp.exp(state.log_alpha)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True, allow_int=True)(
                state.params, minibatch, beta, alpha
            )
            variables, actor_loss, critic_loss, entropy, kl, value = aux
            explained_variance = 1 - jnp.var(returns - value) / (jnp.var(returns) + 1e-8)
            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/entropy": entropy,
                    "actor/kl": kl,
                    "actor/advantage": minibatch.aux["advantages"].mean(),
                    "duals/beta": beta,
                    "duals/alpha": alpha,
                    "critic/loss": critic_loss,
                    "critic/explained_variance": explained_variance,
                    "critic/value": value.mean(),
                    **tally_gradients(grads["params"]),
                }
            )

            updates, optimizer_state = self.optimizer.update(
                grads["params"], state.optimizer_state, state.params["params"]
            )
            variables = {name: variables.get(name, value) for name, value in state.params.items()}
            params = {**variables, "params": optax.apply_updates(state.params["params"], updates)}
            log_beta = jnp.clip(
                state.log_beta + self.cfg.beta_lr * (kl - self.cfg.kl_target) / self.cfg.kl_target,
                jnp.log(self.cfg.beta_min),
                jnp.log(self.cfg.beta_max),
            )
            log_alpha = jnp.clip(
                state.log_alpha - self.cfg.alpha_lr * (entropy - self.cfg.entropy_target),
                jnp.log(self.cfg.alpha_min),
                jnp.log(self.cfg.alpha_max),
            )
            state = state.replace(
                params=params,
                optimizer_state=optimizer_state,
                log_beta=jax.lax.stop_gradient(log_beta),
                log_alpha=jax.lax.stop_gradient(log_alpha),
            )
            return state, None

        def epoch_fn(state: C3POState, key: Key) -> tuple[C3POState, None]:
            permutation = jax.random.permutation(key, batch_size)
            state, _ = jax.lax.scan(minibatch_fn, state, permutation.reshape(self.cfg.num_minibatches, -1))
            return state, None

        num_steps, num_envs, *_ = transitions.second.reward.shape
        batch_size = num_steps * num_envs

        obs = jax.tree.map(lambda leaf: jnp.take(leaf, -1, axis=0), transitions.second.obs)
        _, value = self.network.apply(state.params, obs, temperature=1.0)
        advantages, returns = self.advantage_estimator(
            transitions,
            transitions.aux["value"],
            remove_feature_axis(value),
            self.cfg.gamma,
            self.cfg.gae_lambda,
        )
        if self.cfg.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        transitions = transitions.replace(
            aux={**transitions.aux, "advantages": advantages, "returns": returns}
        )
        transitions = jax.tree.map(lambda x: flatten(x, start_dim=0, end_dim=1), transitions)

        state, _ = jax.lax.scan(epoch_fn, state, jax.random.split(key, self.cfg.update_epochs))
        return state
