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
from boonta.utils import conditional_update, remove_batch_axis
from boonta.utils.typing import Array, Buffer, Key, PyTree

from .wrapper import Wrapper, WrapperState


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
class TCO(Wrapper):
    """Trains the wrapped algorithm under a cost budget, with a cost critic and a learned price.

    The cost of a trajectory has one entry per transition, on its leading time axis. The cost
    critic is an ensemble with its members on a leading axis, and learns from its own buffer,
    which samples one transition at a time. Under renewal it predicts, per cost channel, the
    cost of a fresh block and of one already broken, and the channels count with their weights.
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
    updates_per_step: int = 1
    buffer: Buffer = None
    behaviour_dual: bool = False
    renewal_block: int = 1
    channel_weights: tuple[float, ...] = (1.0,)

    def init(self, key: Key, timestep: Timestep) -> tuple[TCOState, PyTree]:
        algorithm_key, critic_key, action_key = jax.random.split(key, 3)
        algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
        action = self.algorithm.network.apply(
            algorithm_state.params, timestep.obs, temperature=self.target_temperature
        ).sample(seed=action_key)
        critic_params = self.critic_network.init(critic_key, timestep.obs, action)
        log_price = jnp.log(jnp.float32(self.initial_price))
        state = TCOState(
            algorithm_state=algorithm_state,
            log_price=log_price,
            price_state=self.price_optimizer.init(log_price),
            critic_params=critic_params,
            target_critic_params=critic_params,
            critic_state=self.optimizer.init(critic_params["params"]),
            reset_obs=timestep.obs,
            buffer_state=self.buffer.init(
                jax.tree.map(remove_batch_axis, (timestep, action, {}))
            ),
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

    def update(self, state: TCOState, key: Key, trajectory: Trajectory) -> TCOState:
        critic_key, charge_key, spend_key, algo_key = jax.random.split(key, 4)
        renewal = self.renewal_block > 1
        weights = jnp.asarray(self.channel_weights, jnp.float32)

        # every environment's latest first observation, where the target policy's cost is measured
        done = trajectory.terminations | trajectory.truncations
        steps = jnp.arange(done.shape[0]).reshape((-1,) + (1,) * (done.ndim - 1))
        last = jnp.argmax(jnp.where(done, steps, -1), axis=0)
        restarted = jnp.any(done, axis=0)

        def latest(old: Array, new: Array) -> Array:
            extra = (1,) * (new.ndim - done.ndim)
            first = jnp.take_along_axis(new, last.reshape(1, *last.shape, *extra), 0)
            return jnp.where(restarted.reshape(*restarted.shape, *extra), first[0], old)

        reset_obs = jax.tree.map(latest, state.reset_obs, trajectory.next_observations)

        if renewal:
            # the chance that a block breaks each channel, at the behaviour's rate per step
            broken = (self.cost(trajectory) > 0.0).astype(jnp.float32)
            rate = jnp.mean(broken, axis=tuple(range(broken.ndim - 1)))
            behaviour_cost = jnp.sum(
                (1.0 - (1.0 - rate) ** self.renewal_block) * weights
            )
        else:
            behaviour_cost = jnp.mean(self.cost(trajectory))

        buffer_state = self.buffer.add(
            state.buffer_state,
            trajectory.replace(aux={}, initial_carry=None, carry=None),
        )

        def critic_update_fn(carry, keys):
            critic_params, target_critic_params, critic_state = carry
            sample_key, action_key = keys
            # one transition: two timesteps and the action between them
            batch = self.buffer.sample(buffer_state, sample_key)
            obs = jax.tree.map(lambda leaf: leaf[0], batch.observations)
            next_obs = jax.tree.map(lambda leaf: leaf[0], batch.next_observations)
            action = batch.actions[0]
            terminated = batch.terminations[0]
            truncated = batch.truncations[0]
            costs = self.cost(batch)[0].astype(jnp.float32)
            next_action = self.algorithm.network.apply(
                state.algorithm_state.params,
                next_obs,
                temperature=self.target_temperature,
            ).sample(seed=action_key)
            next_raw = jax.lax.stop_gradient(
                jnp.mean(
                    self.critic_network.apply(
                        target_critic_params, next_obs, next_action
                    ),
                    axis=0,
                )
            )
            alive = 1.0 if self.continuing else 1.0 - terminated
            mask = (
                jnp.ones_like(terminated, jnp.float32)
                if self.continuing
                else 1.0 - truncated
            )
            if renewal:
                # a broken channel pays its cost and continues latched until the block renews
                broken = (costs > 0.0).astype(jnp.float32)
                fresh, latched = jnp.split(jnp.maximum(0.0, next_raw), 2, axis=-1)
                alive = alive if self.continuing else alive[..., None]
                renews = 1.0 / self.renewal_block
                latched_target = (
                    self.gamma * alive * (renews * fresh + (1.0 - renews) * latched)
                )
                fresh_target = (
                    broken * (costs + latched_target)
                    + (1.0 - broken) * self.gamma * alive * fresh
                )
                targets = jnp.concatenate([fresh_target, latched_target], axis=-1)
                target_value = fresh_target @ weights
            else:
                next_cost = jnp.maximum(0.0, next_raw[..., 0])
                targets = (
                    (1.0 - self.gamma) * costs + self.gamma * next_cost
                    if self.continuing
                    else costs + self.gamma * alive * next_cost
                )
                target_value = targets

            def critic_loss_fn(params: PyTree) -> tuple[Array, tuple[PyTree, Array]]:
                raw, variables = self.critic_network.apply(
                    params, obs, action, mutable=True
                )
                values = raw if renewal else raw[..., 0]
                errors = (
                    optax.huber_loss(values, targets, delta=self.huber_delta)
                    / self.huber_delta
                )
                if renewal:
                    errors = jnp.mean(errors, axis=-1)
                    values = jnp.maximum(0.0, jnp.split(raw, 2, axis=-1)[0]) @ weights
                # summed over the members, each averaged over the transitions that count
                loss = jnp.sum(errors * mask) / jnp.maximum(jnp.sum(mask), 1.0)
                return loss, (variables, jnp.mean(values, axis=0))

            (loss, (variables, value)), grads = jax.value_and_grad(
                critic_loss_fn, has_aux=True, allow_int=True
            )(critic_params)
            count = jnp.maximum(jnp.sum(mask), 1.0)
            residual = target_value - value
            target_variance = (
                jnp.sum(
                    (target_value - jnp.sum(target_value * mask) / count) ** 2 * mask
                )
                / count
            )
            residual_variance = (
                jnp.sum((residual - jnp.sum(residual * mask) / count) ** 2 * mask)
                / count
            )
            updates, critic_state = self.optimizer.update(
                grads["params"], critic_state, critic_params["params"]
            )
            critic_params = {
                **{
                    name: variables.get(name, value)
                    for name, value in critic_params.items()
                },
                "params": optax.apply_updates(critic_params["params"], updates),
            }
            target_critic_params = (
                {
                    **critic_params,
                    "params": optax.incremental_update(
                        critic_params["params"],
                        target_critic_params["params"],
                        self.tau,
                    ),
                }
                if self.tau < 1.0
                else critic_params
            )
            return (critic_params, target_critic_params, critic_state), (
                loss,
                1.0 - residual_variance / (target_variance + 1e-8),
                optax.tree.norm(grads["params"]),
            )

        sample_key, action_key = jax.random.split(critic_key)
        updated, (losses, explained_variances, grad_norms) = jax.lax.scan(
            critic_update_fn,
            (state.critic_params, state.target_critic_params, state.critic_state),
            (
                jax.random.split(sample_key, self.updates_per_step),
                jax.random.split(action_key, self.updates_per_step),
            ),
        )
        can_sample = self.buffer.can_sample(buffer_state)
        critic_params, target_critic_params, critic_state = conditional_update(
            updated,
            (state.critic_params, state.target_critic_params, state.critic_state),
            can_sample,
        )

        price = jnp.exp(state.log_price)
        # a block's cost is already a total; a per-step cost adds up over the horizon
        horizon = 1.0 if renewal or not self.continuing else 1.0 / (1.0 - self.gamma)
        has_reward_weight = hasattr(self.algorithm, "reward_weight")
        cost_weight = price / (1.0 + price) if has_reward_weight else price

        def charge(params: PyTree, apply: Callable, observations: PyTree, **kwargs):
            # the actor pays the cost critic's most pessimistic member for its action
            action = apply(params).sample(seed=charge_key)
            raw = self.critic_network.apply(critic_params, observations, action)
            cost = (
                jnp.max(
                    jnp.maximum(0.0, jnp.split(raw, 2, axis=-1)[0]) @ weights, axis=0
                )
                if renewal
                else jnp.maximum(0.0, jnp.max(raw[..., 0], axis=0))
            )
            return cost_weight * horizon * cost

        replacements = {"auxiliary_losses": (*self.algorithm.auxiliary_losses, charge)}
        if has_reward_weight:
            replacements["reward_weight"] = 1.0 / (1.0 + price)
        charged = dataclasses.replace(self.algorithm, **replacements)
        algorithm_state = charged.update(state.algorithm_state, algo_key, trajectory)

        reset_action = self.algorithm.network.apply(
            algorithm_state.params, reset_obs, temperature=self.target_temperature
        ).sample(seed=spend_key)
        reset_raw = self.critic_network.apply(critic_params, reset_obs, reset_action)
        if renewal:
            block_scale = (
                self.renewal_block * (1.0 - self.gamma) if self.continuing else 1.0
            )
            fresh = jnp.maximum(0.0, jnp.split(reset_raw, 2, axis=-1)[0]) @ weights
            target_cost = jnp.mean(block_scale * jnp.max(fresh, axis=0))
        else:
            target_cost = jnp.mean(jnp.maximum(0.0, jnp.max(reset_raw[..., 0], axis=0)))

        spent = behaviour_cost if self.behaviour_dual else target_cost
        lox.log(
            {
                "tco/price": price,
                "tco/target_cost": target_cost,
                "tco/behaviour_cost": behaviour_cost,
                "tco/critic_loss": jnp.where(can_sample, jnp.mean(losses), 0.0),
                "tco/critic_explained_variance": jnp.where(
                    can_sample, jnp.mean(explained_variances), 0.0
                ),
                "tco/critic_grad_norm": jnp.where(
                    can_sample, jnp.mean(grad_norms), 0.0
                ),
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
