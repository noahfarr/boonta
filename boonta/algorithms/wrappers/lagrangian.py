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

from ..advantage_estimators import generalized_advantage_estimator
from .wrapper import Wrapper, WrapperState


@struct.dataclass
class LagrangianState(WrapperState):
    step: Array
    log_price: Array
    price_state: optax.OptState
    critic_params: PyTree
    critic_state: optax.OptState


@dataclass
class Lagrangian(Wrapper):
    cost: Callable[[Transition], Array] = None
    budget: float = 0.0
    initial_price: float = 1.0
    max_price: float = float("inf")
    price_optimizer: optax.GradientTransformation = None
    critic_network: nn.Module = None
    optimizer: optax.GradientTransformation = None
    cost_gamma: float = 0.99
    cost_lambda: float = 0.95
    update_epochs: int = 1

    def cost_value(self, critic_params: PyTree, obs: PyTree) -> Array:
        return remove_feature_axis(self.critic_network.apply(critic_params, obs))

    def synchronize(self, state: LagrangianState) -> LagrangianState:
        return state.replace(algorithm_state=state.algorithm_state.replace(step=state.step))

    def init(self, key: Key, timestep: Timestep) -> tuple[LagrangianState, PyTree]:
        algorithm_key, critic_key = jax.random.split(key)
        algorithm_state, carry = self.algorithm.init(algorithm_key, timestep)
        critic_params = self.critic_network.init(critic_key, timestep.obs)
        log_price = jnp.log(jnp.float32(self.initial_price))
        state = LagrangianState(
            algorithm_state=algorithm_state,
            step=algorithm_state.step,
            log_price=log_price,
            price_state=self.price_optimizer.init(log_price),
            critic_params=critic_params,
            critic_state=self.optimizer.init(critic_params),
        )
        return state, carry

    def step(
        self, state: LagrangianState, carry: PyTree, key: Key, timestep: Timestep, temperature: float = 1.0
    ) -> tuple[LagrangianState, PyTree, Array, PyTree]:
        state = self.synchronize(state)
        algorithm_state, carry, action, aux = self.algorithm.step(
            state.algorithm_state, carry, key, timestep, temperature
        )
        return state.replace(algorithm_state=algorithm_state), carry, action, aux

    def update(self, state: LagrangianState, key: Key, transitions: Transition) -> LagrangianState:
        state = self.synchronize(state)
        costs = self.cost(transitions)
        costed = transitions.replace(second=transitions.second.replace(reward=costs))
        obs = transitions.first.obs
        last_obs = jax.tree.map(lambda leaf: leaf[-1], transitions.second.obs)
        values = self.cost_value(state.critic_params, obs)
        bootstrap = self.cost_value(state.critic_params, last_obs)
        cost_advantages, targets = generalized_advantage_estimator(
            costed, values, bootstrap, self.cost_gamma, self.cost_lambda
        )
        targets = jax.lax.stop_gradient(targets)

        def critic_loss(critic_params: PyTree) -> Array:
            return 0.5 * jnp.mean((self.cost_value(critic_params, obs) - targets) ** 2)

        def epoch_fn(carry: tuple, _) -> tuple[tuple, Array]:
            critic_params, critic_state = carry
            loss, grads = jax.value_and_grad(critic_loss)(critic_params)
            updates, critic_state = self.optimizer.update(grads, critic_state, critic_params)
            return (optax.apply_updates(critic_params, updates), critic_state), loss

        (critic_params, critic_state), losses = jax.lax.scan(
            epoch_fn, (state.critic_params, state.critic_state), length=self.update_epochs
        )

        price = jnp.exp(state.log_price)
        estimator = self.algorithm.advantage_estimator

        def advantage_estimator(
            transitions: Transition, values: Array, bootstrap: Array, *args, **kwargs
        ) -> tuple[Array, Array]:
            advantages, returns = estimator(transitions, values, bootstrap, *args, **kwargs)
            return (advantages - price * cost_advantages) / (1.0 + price), returns

        priced = dataclasses.replace(self.algorithm, advantage_estimator=advantage_estimator)
        algorithm_state = priced.update(state.algorithm_state, key, transitions)

        spent = jnp.mean(costs)
        lox.log(
            {
                "lagrangian/price": price,
                "lagrangian/cost": spent,
                "lagrangian/cost_value": jnp.mean(values),
                "lagrangian/critic_loss": losses[-1],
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
