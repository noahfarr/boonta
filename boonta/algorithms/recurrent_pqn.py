from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import (Timestep, Transition, add_feature_axis,
                          canonicalize_dtype, remove_feature_axis,
                          remove_time_axis)
from boonta.utils.typing import Array, Key, PyTree

from .action_value_estimators import q_lambda


@struct.dataclass(frozen=True)
class RecurrentPQNConfig:
    num_minibatches: int
    update_epochs: int
    gamma: float
    q_lambda: float


@struct.dataclass(frozen=True)
class RecurrentPQNState:
    step: Array
    params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentPQN:
    cfg: RecurrentPQNConfig
    network: nn.Module
    exploration_schedule: optax.Schedule
    optimizer: optax.GradientTransformation
    auxiliary_losses: tuple[Callable, ...] = ()
    action_value_estimator: Callable = q_lambda

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentPQNState, PyTree]:
        network_key, carry_key = jax.random.split(key)

        carry = self.network.initialize_carry(
            carry_key, (*timestep.reward.shape, 1)
        )
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            sequence.action,
            sequence.reward,
            sequence.done,
            carry=carry,
            temperature=1.0,
        )
        optimizer_state = self.optimizer.init(params["params"])

        state = RecurrentPQNState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            optimizer_state=optimizer_state,
        )

        return state, carry

    def step(
        self,
        state: RecurrentPQNState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[RecurrentPQNState, PyTree, Array, PyTree]:
        sequence = timestep.to_sequence()
        carry, dist = self.network.apply(
            state.params,
            sequence.obs,
            sequence.action,
            sequence.reward,
            sequence.done,
            carry=carry,
            temperature=self.exploration_schedule(state.step) * temperature,
        )
        action = remove_time_axis(dist.sample(seed=key))

        aux = {"q_values": remove_time_axis(dist.preferences)}
        return state, carry, action, aux

    def update(
        self, state: RecurrentPQNState, key: Key, transitions: Transition
    ) -> RecurrentPQNState:
        def loss_fn(
            params: PyTree, trajectory: Transition, carry: PyTree
        ) -> tuple[Array, tuple[PyTree, Array]]:
            timesteps = trajectory.first
            (_, dist), variables = self.network.apply(
                params,
                timesteps.obs,
                timesteps.action,
                timesteps.reward,
                timesteps.done,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )
            q_values = dist.preferences
            q_value = remove_feature_axis(
                jnp.take_along_axis(
                    q_values, add_feature_axis(trajectory.second.action), axis=-1
                )
            )
            target_q_value = trajectory.aux["target_q_value"]
            td_error = (q_value - target_q_value) * (1.0 - trajectory.second.truncated)
            loss = 0.5 * (td_error**2).mean()

            def apply(params: PyTree, temperature: float) -> PyTree:
                _, dist = self.network.apply(
                    params,
                    timesteps.obs,
                    timesteps.action,
                    timesteps.reward,
                    timesteps.done,
                    carry=carry,
                    temperature=temperature,
                )
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + jnp.mean(auxiliary_loss(
                    params=params,
                    apply=apply,
                    transitions=trajectory,
                    dist=dist,
                    q_values=q_values,
                    carry=carry,
                    variables=variables,
                ))
            return loss, (variables, q_value)

        num_steps, num_envs = transitions.second.reward.shape

        sequence, final_carry = transitions.tail()
        _, dist = self.network.apply(
            state.params,
            sequence.obs,
            sequence.action,
            sequence.reward,
            sequence.done,
            carry=final_carry,
            temperature=1.0,
        )
        q_values = dist.preferences[:, -1]
        target_q_value = self.action_value_estimator(
            transitions, q_values, self.cfg.gamma, self.cfg.q_lambda
        )
        transitions = transitions.replace(
            aux={**transitions.aux, "target_q_value": target_q_value}
        )
        initial_carry = transitions.start
        transitions = transitions.replace(carry=None)

        transitions = jax.tree.map(
            lambda leaf: leaf.reshape(
                leaf.shape[0], -1, self.cfg.num_minibatches, *leaf.shape[2:]
            ),
            transitions,
        )
        initial_carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.cfg.num_minibatches, *leaf.shape[1:]),
            initial_carry,
        )

        def minibatch_fn(
            state: RecurrentPQNState, indices: Array
        ) -> tuple[RecurrentPQNState, tuple]:
            trajectory = jax.tree.map(
                lambda leaf: jax.vmap(
                    lambda block, index: block[:, index], in_axes=(1, 0)
                )(leaf, indices),
                transitions,
            )
            carry = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                initial_carry,
            )
            target_q_value = trajectory.aux["target_q_value"]

            (loss, (variables, q_value)), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, trajectory, carry)
            explained_variance = 1 - jnp.var(target_q_value - q_value) / (
                jnp.var(target_q_value) + 1e-8
            )
            lox.log(
                {
                    "critic/loss": loss,
                    "critic/explained_variance": explained_variance,
                    "critic/q_value": q_value.mean(),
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
            minibatch_indices = jax.vmap(jax.random.permutation, in_axes=(0, None))(
                jax.random.split(key, num_envs // self.cfg.num_minibatches),
                self.cfg.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)

            return state, None

        keys = jax.random.split(key, self.cfg.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state
