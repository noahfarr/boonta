import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import conditional_update, remove_batch_axis, remove_feature_axis
from boonta.utils.typing import Array, Buffer, Key, PyTree

from .wrapper import Wrapper, WrapperState


def _huber_loss(pred: Array, target: Array, delta: float) -> Array:
    diff = pred - target
    abs_diff = jnp.abs(diff)
    return jnp.where(abs_diff < delta, 0.5 * (diff**2) / delta, abs_diff - 0.5 * delta)


def _expectation(raw: Array, cost_vmax: float, num_bins: int) -> Array:
    if num_bins > 0:
        half_width = cost_vmax / (2 * num_bins)
        centers = jnp.linspace(half_width, cost_vmax - half_width, num_bins)
        return jnp.sum(jax.nn.softmax(raw, axis=-1) * centers, axis=-1)
    return remove_feature_axis(raw)


def _conservative(values: Array, batch_ndim: int) -> Array:
    if values.ndim == batch_ndim + 1:
        return jnp.max(values, axis=0)
    return values


def _mean_critics(values: Array, batch_ndim: int) -> Array:
    if values.ndim == batch_ndim + 1:
        return jnp.mean(values, axis=0)
    return values


def _renewal_fresh(raw: Array, channel_weights: tuple[float, ...] | None) -> Array:
    fresh, _ = jnp.split(raw, 2, axis=-1)
    fresh = jnp.maximum(0.0, fresh)
    if channel_weights is not None:
        weights = jnp.asarray(channel_weights, dtype=fresh.dtype)
        return jnp.sum(fresh * weights, axis=-1)
    return jnp.sum(fresh, axis=-1)


def _renewal_behaviour_cost(
    violations: Array,
    batch_ndim: int,
    renewal_block: int,
    channel_weights: tuple[float, ...] | None,
) -> Array:
    v = (violations > 0.0).astype(jnp.float32)
    if v.ndim == batch_ndim:
        v = v[..., None]
    rate = jnp.clip(jnp.mean(v, axis=tuple(range(v.ndim - 1))), 0.0, 1.0)
    block_prob = 1.0 - (1.0 - rate) ** renewal_block
    if channel_weights is not None:
        weights = jnp.asarray(channel_weights, dtype=block_prob.dtype)
        return jnp.sum(block_prob * weights)
    return jnp.sum(block_prob)


def _refresh_resets(reset_obs: PyTree, next_obs: PyTree, done: Array) -> PyTree:
    any_done = jnp.any(done, axis=0)
    steps = jnp.arange(done.shape[0]).reshape((-1,) + (1,) * (done.ndim - 1))
    last_index = jnp.argmax(jnp.where(done, steps, -1), axis=0)

    def pick(old: Array, new: Array) -> Array:
        extra = new.ndim - done.ndim
        index = last_index.reshape((1, *last_index.shape, *(1,) * extra))
        latest = jnp.take_along_axis(new, index, axis=0)[0]
        mask = any_done.reshape((*any_done.shape, *(1,) * extra))
        return jnp.where(mask, latest, old)

    return jax.tree.map(pick, reset_obs, next_obs)


@struct.dataclass
class TCOState(WrapperState):
    log_price: Array
    price_state: optax.OptState
    critic_params: PyTree
    target_critic_params: PyTree
    critic_state: optax.OptState
    reset_obs: PyTree = struct.field(metadata={"partition_spec": P("data")})
    buffer_state: Any = struct.field(
        metadata={"partition_spec": P("data")}, default=None
    )


@dataclass
class _Charge:
    critic_network: nn.Module
    critic_params: PyTree
    weight: Array
    horizon: float
    temperature: float
    cost_vmax: float
    num_bins: int
    key: Key
    renewal_block: int = 1
    channel_weights: tuple[float, ...] | None = None

    def __call__(
        self, params: PyTree, apply: Callable, observations: PyTree, **kwargs
    ) -> Array:
        action = apply(params).sample(seed=self.key)
        raw = self.critic_network.apply(self.critic_params, observations, action)
        # one reward per agent: the batch has every axis of the action but its last
        batch_ndim = action.ndim - 1
        if self.renewal_block > 1:
            values = _renewal_fresh(raw, self.channel_weights)
            cost = _conservative(values, batch_ndim)
            return self.weight * self.horizon * cost
        values = _expectation(raw, self.cost_vmax, self.num_bins)
        cost = jnp.maximum(0.0, _conservative(values, batch_ndim))
        return self.weight * self.horizon * cost


@dataclass
class TCO(Wrapper):
    """Trains the wrapped algorithm under a cost budget, with a cost critic and a learned price.

    The cost of a trajectory has one entry per transition, on its leading time axis. The cost
    critic learns from its own buffer, which samples one transition at a time.
    """

    cost: Callable[[Trajectory], Array] = lambda trajectory: trajectory.timesteps.info[
        "cost"
    ][1:]
    budget: float = 0.0
    initial_price: float = 1.0
    min_price: float = 0.0
    max_price: float = float("inf")
    price_optimizer: optax.GradientTransformation = None
    target_temperature: float = 0.0
    critic_network: nn.Module = None
    optimizer: optax.GradientTransformation = None
    gamma: float = 0.99
    continuing: bool = True
    tau: float = 1.0
    huber_delta: float = 1.0
    cost_vmax: float = 0.0
    num_bins: int = 0
    updates_per_step: int = 1
    buffer: Buffer = None
    behaviour_dual: bool = False
    renewal_block: int = 1
    channel_weights: tuple[float, ...] | None = None

    def target_action(self, params: PyTree, key: Key, obs: PyTree) -> Array:
        dist = self.algorithm.network.apply(
            params, obs, temperature=self.target_temperature
        )
        return jax.lax.stop_gradient(dist.sample(seed=key))

    def init(self, key: Key, timestep: Timestep) -> tuple[TCOState, PyTree]:
        algorithm_key, critic_key, action_key = jax.random.split(key, 3)
        algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
        action = self.target_action(algorithm_state.params, action_key, timestep.obs)
        critic_params = self.critic_network.init(critic_key, timestep.obs, action)
        log_price = jnp.log(jnp.float32(self.initial_price))
        buffer_state = self.buffer.init(
            jax.tree.map(remove_batch_axis, (timestep, action, {}))
        )
        state = TCOState(
            algorithm_state=algorithm_state,
            log_price=log_price,
            price_state=self.price_optimizer.init(log_price),
            critic_params=critic_params,
            target_critic_params=critic_params,
            critic_state=self.optimizer.init(critic_params["params"]),
            reset_obs=timestep.obs,
            buffer_state=buffer_state,
        )
        return state, carry

    def step(
        self,
        state: TCOState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[TCOState, PyTree, Array, PyTree]:
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, carry, key, timestep, temperature
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def _critic_update(
        self,
        critic_params: PyTree,
        target_critic_params: PyTree,
        critic_state: optax.OptState,
        state: TCOState,
        minibatch: Trajectory,
        key: Key,
    ) -> tuple[PyTree, PyTree, optax.OptState, tuple[Array, Array, Array]]:
        # the minibatch holds one transition: two timesteps and the action between them
        obs = jax.tree.map(lambda leaf: leaf[0], minibatch.observations)
        next_obs = jax.tree.map(lambda leaf: leaf[0], minibatch.next_observations)
        action = minibatch.actions[0]
        reward = minibatch.rewards[0]
        terminated = minibatch.terminations[0]
        truncated = minibatch.truncations[0]
        next_action = self.target_action(state.algorithm_state.params, key, next_obs)
        next_raw = self.critic_network.apply(
            target_critic_params, next_obs, next_action
        )
        if self.renewal_block > 1:
            g = self.cost(minibatch)[0].astype(jnp.float32)
            batch_ndim = reward.ndim
            if g.ndim == batch_ndim:
                g = g[..., None]
            v = (g > 0.0).astype(jnp.float32)
            next_ul = (
                jnp.mean(next_raw, axis=0)
                if next_raw.ndim == batch_ndim + 2
                else next_raw
            )
            next_u, next_l = jnp.split(next_ul, 2, axis=-1)
            p = 1.0 / self.renewal_block
            next_u = jax.lax.stop_gradient(jnp.maximum(0.0, next_u))
            next_l = jax.lax.stop_gradient(jnp.maximum(0.0, next_l))
            if self.continuing:
                next_l_target = self.gamma * (p * next_u + (1.0 - p) * next_l)
                target_u = v * (g + next_l_target) + (1.0 - v) * self.gamma * next_u
                mask = jnp.ones_like(reward)
            else:
                alive = 1.0 - terminated[..., None]
                next_l_target = self.gamma * alive * (p * next_u + (1.0 - p) * next_l)
                target_u = (
                    v * (g + next_l_target) + (1.0 - v) * self.gamma * alive * next_u
                )
                mask = 1.0 - truncated
            targets = jnp.concatenate([target_u, next_l_target], axis=-1)
            target_value = _renewal_fresh(targets, self.channel_weights)

            def critic_loss(params: PyTree) -> tuple[Array, tuple[PyTree, Array]]:
                raw, variables = self.critic_network.apply(
                    params, obs, action, mutable=True
                )
                target_b = (
                    jnp.broadcast_to(targets, raw.shape)
                    if raw.ndim == targets.ndim + 1
                    else targets
                )
                per_step = jnp.mean(
                    _huber_loss(raw, target_b, self.huber_delta), axis=-1
                )
                mask_b = (
                    jnp.broadcast_to(mask, per_step.shape)
                    if per_step.ndim > mask.ndim
                    else mask
                )
                loss = jnp.sum(per_step * mask_b) / jnp.maximum(jnp.sum(mask_b), 1.0)
                if raw.ndim == targets.ndim + 1:
                    loss = loss * raw.shape[0]
                pred_value = _mean_critics(
                    _renewal_fresh(raw, self.channel_weights), batch_ndim
                )
                return loss, (variables, pred_value)
        else:
            costs = self.cost(minibatch)[0]
            batch_ndim = costs.ndim
            next_cost = jax.lax.stop_gradient(
                jnp.maximum(
                    0.0,
                    _mean_critics(
                        _expectation(next_raw, self.cost_vmax, self.num_bins),
                        batch_ndim,
                    ),
                )
            )
            if self.continuing:
                targets = (1.0 - self.gamma) * costs + self.gamma * next_cost
                mask = jnp.ones_like(costs)
            else:
                targets = costs + self.gamma * (1.0 - terminated) * next_cost
                mask = 1.0 - truncated
            target_value = targets

            def critic_loss(params: PyTree) -> tuple[Array, tuple[PyTree, Array]]:
                raw, variables = self.critic_network.apply(
                    params, obs, action, mutable=True
                )
                values = _expectation(raw, self.cost_vmax, self.num_bins)
                if self.num_bins > 0:
                    support = jnp.linspace(0.0, self.cost_vmax, self.num_bins + 1)
                    sigma = 0.75 * self.cost_vmax / self.num_bins
                    clipped = jnp.clip(targets, 0.0, self.cost_vmax)
                    cdf = jax.scipy.special.erf(
                        (support - clipped[..., None]) / (jnp.sqrt(2.0) * sigma)
                    )
                    probs = jnp.diff(cdf, axis=-1)
                    target_probs = probs / probs.sum(axis=-1, keepdims=True)
                    if raw.ndim == batch_ndim + 2:
                        target_probs = jnp.broadcast_to(target_probs, raw.shape)
                    per_step = optax.softmax_cross_entropy(raw, target_probs)
                else:
                    target_b = (
                        jnp.broadcast_to(targets, values.shape)
                        if values.ndim == batch_ndim + 1
                        else targets
                    )
                    per_step = _huber_loss(values, target_b, self.huber_delta)

                mask_b = (
                    jnp.broadcast_to(mask, per_step.shape)
                    if per_step.ndim > mask.ndim
                    else mask
                )
                loss = jnp.sum(per_step * mask_b) / jnp.maximum(jnp.sum(mask_b), 1.0)
                if values.ndim == batch_ndim + 1:
                    loss = loss * values.shape[0]
                return loss, (variables, _mean_critics(values, batch_ndim))

        (loss, (variables, pred_value)), grads = jax.value_and_grad(
            critic_loss, has_aux=True, allow_int=True
        )(critic_params)
        valid = jnp.maximum(jnp.sum(mask), 1.0)
        residual = target_value - pred_value
        target_var = (
            jnp.sum(((target_value - jnp.sum(target_value * mask) / valid) ** 2) * mask)
            / valid
        )
        residual_var = (
            jnp.sum(((residual - jnp.sum(residual * mask) / valid) ** 2) * mask) / valid
        )
        explained_variance = 1.0 - residual_var / (target_var + 1e-8)
        grad_norm = optax.tree.norm(grads["params"])
        updates, critic_state = self.optimizer.update(
            grads["params"], critic_state, critic_params["params"]
        )
        variables = {
            name: variables.get(name, value) for name, value in critic_params.items()
        }
        critic_params = {
            **variables,
            "params": optax.apply_updates(critic_params["params"], updates),
        }
        if self.tau < 1.0:
            target_critic_params = {
                **critic_params,
                "params": optax.incremental_update(
                    critic_params["params"],
                    target_critic_params["params"],
                    self.tau,
                ),
            }
        else:
            target_critic_params = critic_params
        return (
            critic_params,
            target_critic_params,
            critic_state,
            (loss, explained_variance, grad_norm),
        )

    def update(self, state: TCOState, key: Key, trajectory: Trajectory) -> TCOState:
        critic_key, charge_key, spend_key, algo_key = jax.random.split(key, 4)

        done = trajectory.terminations | trajectory.truncations
        reset_obs = _refresh_resets(state.reset_obs, trajectory.next_observations, done)
        if self.renewal_block > 1:
            behaviour_cost = _renewal_behaviour_cost(
                self.cost(trajectory),
                trajectory.rewards.ndim,
                self.renewal_block,
                self.channel_weights,
            )
        else:
            behaviour_cost = jnp.mean(self.cost(trajectory))

        buffer_state = self.buffer.add(
            state.buffer_state,
            trajectory.replace(aux={}, initial_carry=None, carry=None),
        )
        sample_key, step_key = jax.random.split(critic_key)
        sample_keys = jax.random.split(sample_key, self.updates_per_step)
        step_keys = jax.random.split(step_key, self.updates_per_step)

        def draw(carry, keys):
            critic_params, target_critic_params, critic_state = carry
            s_key, u_key = keys
            batch = self.buffer.sample(buffer_state, s_key)
            critic_params, target_critic_params, critic_state, stats = (
                self._critic_update(
                    critic_params,
                    target_critic_params,
                    critic_state,
                    state,
                    batch,
                    u_key,
                )
            )
            return (critic_params, target_critic_params, critic_state), stats

        updated, (losses, explained_variances, grad_norms) = jax.lax.scan(
            draw,
            (state.critic_params, state.target_critic_params, state.critic_state),
            (sample_keys, step_keys),
        )
        can_sample = self.buffer.can_sample(buffer_state)
        critic_params, target_critic_params, critic_state = conditional_update(
            updated,
            (state.critic_params, state.target_critic_params, state.critic_state),
            can_sample,
        )
        critic_loss = jnp.where(can_sample, jnp.mean(losses), 0.0)
        critic_explained_variance = jnp.where(
            can_sample, jnp.mean(explained_variances), 0.0
        )
        critic_grad_norm = jnp.where(can_sample, jnp.mean(grad_norms), 0.0)

        price = jnp.exp(state.log_price)
        horizon = (
            1.0
            if self.renewal_block > 1 or not self.continuing
            else 1.0 / (1.0 - self.gamma)
        )
        has_reward_weight = hasattr(self.algorithm, "reward_weight")
        cost_weight = price / (1.0 + price) if has_reward_weight else price

        charge = _Charge(
            self.critic_network,
            critic_params,
            cost_weight,
            horizon,
            self.target_temperature,
            self.cost_vmax,
            self.num_bins,
            charge_key,
            self.renewal_block,
            self.channel_weights,
        )
        replacements = {"auxiliary_losses": (*self.algorithm.auxiliary_losses, charge)}
        if has_reward_weight:
            replacements["reward_weight"] = 1.0 / (1.0 + price)
        charged = dataclasses.replace(self.algorithm, **replacements)
        algorithm_state = charged.update(state.algorithm_state, algo_key, trajectory)

        reset_action = self.target_action(algorithm_state.params, spend_key, reset_obs)
        reset_raw = self.critic_network.apply(critic_params, reset_obs, reset_action)
        batch_ndim = reset_action.ndim - 1
        if self.renewal_block > 1:
            reset_values = _renewal_fresh(reset_raw, self.channel_weights)
            block_scale = (
                self.renewal_block * (1.0 - self.gamma) if self.continuing else 1.0
            )
            target_cost = jnp.mean(
                block_scale * _conservative(reset_values, batch_ndim)
            )
        else:
            reset_values = _expectation(reset_raw, self.cost_vmax, self.num_bins)
            target_cost = jnp.mean(
                jnp.maximum(0.0, _conservative(reset_values, batch_ndim))
            )

        spent = behaviour_cost if self.behaviour_dual else target_cost
        lox.log(
            {
                "tco/price": price,
                "tco/target_cost": target_cost,
                "tco/behaviour_cost": behaviour_cost,
                "tco/critic_loss": critic_loss,
                "tco/critic_explained_variance": critic_explained_variance,
                "tco/critic_grad_norm": critic_grad_norm,
            }
        )
        updates, price_state = self.price_optimizer.update(
            self.budget - spent, state.price_state, state.log_price
        )
        return state.replace(
            algorithm_state=algorithm_state,
            log_price=jnp.clip(
                optax.apply_updates(state.log_price, updates),
                jnp.log(self.min_price),
                jnp.log(self.max_price),
            ),
            price_state=price_state,
            critic_params=critic_params,
            target_critic_params=target_critic_params,
            critic_state=critic_state,
            reset_obs=reset_obs,
            buffer_state=buffer_state,
        )
