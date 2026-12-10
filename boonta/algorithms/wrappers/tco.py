import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import Array, Key, PyTree, Timestep, Transition, remove_feature_axis

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class TCOState(WrapperState):
    step: Array
    log_price: Array
    price_state: optax.OptState
    critic_params: PyTree
    critic_state: optax.OptState


@dataclass
class _Charge:
    advantage_network: nn.Module
    advantage_params: PyTree
    price: Array
    horizon: float
    temperature: float
    key: Key

    def __call__(self, params: PyTree, apply: Callable, transitions: Transition, **kwargs) -> Array:
        action = apply(params, temperature=self.temperature).sample(seed=self.key)
        advantage = self.advantage_network.apply(self.advantage_params, transitions.first.obs, action)
        return self.price * self.horizon * remove_feature_axis(advantage)


@dataclass
class TCO(Wrapper):
    cost: Callable[[Transition], Array] = lambda transitions: transitions.second.info["cost"]
    budget: float = 0.0
    initial_price: float = 1.0
    max_price: float = float("inf")
    price_optimizer: optax.GradientTransformation = None
    target_temperature: float = 0.0
    value_network: nn.Module = None
    advantage_network: nn.Module = None
    optimizer: optax.GradientTransformation = None
    gamma: float = 0.99
    td_lambda: float = 0.95
    update_epochs: int = 1
    num_minibatches: int = 1

    def cost_value(self, critic_params: PyTree, obs: PyTree) -> Array:
        return remove_feature_axis(self.value_network.apply(critic_params["value"], obs))

    def cost_advantage(
        self, critic_params: PyTree, obs: PyTree, action: Array, target_action: Array
    ) -> Array:
        def advantage(action: Array) -> Array:
            return remove_feature_axis(
                self.advantage_network.apply(critic_params["advantage"], obs, action)
            )

        return advantage(action) - advantage(target_action)

    def target_action(self, state: TCOState, key: Key, timestep: Timestep) -> Array:
        _, _, action, _ = self.algorithm.step(
            state.algorithm_state, None, key, timestep, self.target_temperature
        )
        return jax.lax.stop_gradient(action)

    def synchronize(self, state: TCOState) -> TCOState:
        return state.replace(algorithm_state=state.algorithm_state.replace(step=state.step))

    def init(self, key: Key, timestep: Timestep) -> tuple[TCOState, PyTree]:
        algorithm_key, value_key, advantage_key = jax.random.split(key, 3)
        algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
        critic_params = {
            "value": self.value_network.init(value_key, timestep.obs),
            "advantage": self.advantage_network.init(
                advantage_key, timestep.obs, timestep.action
            ),
        }
        log_price = jnp.log(jnp.float32(self.initial_price))
        state = TCOState(
            algorithm_state=algorithm_state,
            step=algorithm_state.step,
            log_price=log_price,
            price_state=self.price_optimizer.init(log_price),
            critic_params=critic_params,
            critic_state=self.optimizer.init(critic_params),
        )
        return state, carry

    def step(
        self, state: TCOState, carry: PyTree, key: Key, timestep: Timestep, temperature: float = 1.0
    ) -> tuple[TCOState, PyTree, Array, PyTree]:
        state = self.synchronize(state)
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, carry, key, timestep, temperature
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def update(self, state: TCOState, key: Key, transitions: Transition) -> TCOState:
        state = self.synchronize(state)
        target_key, charge_key, key = jax.random.split(key, 3)
        costs = self.cost(transitions)
        rates = (1.0 - self.gamma) * costs
        obs = transitions.first.obs
        target_action = self.target_action(state, target_key, transitions.first)
        next_cost = self.cost_value(state.critic_params, transitions.second.obs)

        def scan_fn(carry: tuple, x: tuple) -> tuple[tuple, Array]:
            lambda_return, cut = carry
            cost, value, terminated, truncated = x
            bootstrap = jnp.where(
                cut, value, self.td_lambda * lambda_return + (1.0 - self.td_lambda) * value
            )
            lambda_return = cost + self.gamma * (1.0 - terminated) * bootstrap
            return (lambda_return, truncated), lambda_return

        last_cost = jnp.take(next_cost, -1, axis=0)
        _, targets = jax.lax.scan(
            scan_fn,
            (last_cost, jnp.zeros_like(last_cost, bool)),
            (rates, next_cost, transitions.second.terminated, transitions.second.truncated),
            reverse=True,
        )
        targets = jax.lax.stop_gradient(targets)
        mask = 1.0 - transitions.second.truncated
        *batch_shape, _ = transitions.second.action.shape
        batch = (obs, transitions.second.action, target_action, targets, mask)
        batch = jax.tree.map(lambda leaf: leaf.reshape(-1, *leaf.shape[len(batch_shape):]), batch)

        def critic_loss(critic_params: PyTree, minibatch: tuple) -> Array:
            obs, action, target_action, targets, mask = minibatch
            values = self.cost_value(critic_params, obs) + self.cost_advantage(
                critic_params, obs, action, target_action
            )
            return 0.5 * jnp.sum(mask * (values - targets) ** 2) / jnp.maximum(jnp.sum(mask), 1.0)

        def minibatch_fn(carry: tuple, minibatch: tuple) -> tuple[tuple, Array]:
            critic_params, critic_state = carry
            loss, grads = jax.value_and_grad(critic_loss)(critic_params, minibatch)
            updates, critic_state = self.optimizer.update(grads, critic_state, critic_params)
            return (optax.apply_updates(critic_params, updates), critic_state), loss

        def epoch_fn(carry: tuple, key: Key) -> tuple[tuple, Array]:
            permutation = jax.random.permutation(key, mask.size)
            minibatches = jax.tree.map(
                lambda leaf: leaf[permutation].reshape(
                    self.num_minibatches, -1, *leaf.shape[1:]
                ),
                batch,
            )
            return jax.lax.scan(minibatch_fn, carry, minibatches)

        key, epoch_key = jax.random.split(key)
        (critic_params, critic_state), losses = jax.lax.scan(
            epoch_fn,
            (state.critic_params, state.critic_state),
            jax.random.split(epoch_key, self.update_epochs),
        )

        spent = jnp.mean(costs)
        charge = _Charge(
            self.advantage_network,
            critic_params["advantage"],
            jnp.exp(state.log_price),
            1.0 / (1.0 - self.gamma),
            self.target_temperature,
            charge_key,
        )
        charged = dataclasses.replace(
            self.algorithm, auxiliary_losses=(*self.algorithm.auxiliary_losses, charge)
        )
        algorithm_state = charged.update(state.algorithm_state, key, transitions)

        lox.log(
            {
                "tco/price": jnp.exp(state.log_price),
                "tco/target_cost": jnp.mean(self.cost_value(critic_params, obs)),
                "tco/behaviour_cost": spent,
                "tco/critic_loss": jnp.mean(losses[-1]),
            }
        )
        updates, price_state = self.price_optimizer.update(
            self.budget - spent, state.price_state, state.log_price
        )
        return state.replace(
            algorithm_state=algorithm_state,
            log_price=jnp.minimum(optax.apply_updates(state.log_price, updates), jnp.log(self.max_price)),
            price_state=price_state,
            critic_params=critic_params,
            critic_state=critic_state,
        )
