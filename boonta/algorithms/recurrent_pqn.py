from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.utils import (Timestep, Trajectory, add_feature_axis,
                          canonicalize_dtype, remove_feature_axis,
                          remove_time_axis)
from boonta.utils.typing import Array, Key, PyTree

from .action_value_estimators import q_lambda


@struct.dataclass(frozen=True)
class RecurrentPQNState:
    step: Array
    params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentPQN:
    network: nn.Module
    exploration_schedule: optax.Schedule
    optimizer: optax.GradientTransformation
    num_minibatches: int
    update_epochs: int
    gamma: float
    q_lambda: float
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
            done=sequence.done,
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
            done=sequence.done,
            carry=carry,
            temperature=self.exploration_schedule(state.step) * temperature,
        )
        action = remove_time_axis(dist.sample(seed=key))

        aux = {"q_values": remove_time_axis(dist.preferences)}
        return state, carry, action, aux

    def update(
        self, state: RecurrentPQNState, key: Key, trajectory: Trajectory
    ) -> RecurrentPQNState:
        def loss_fn(
            params: PyTree,
            observations: PyTree,
            dones: Array,
            actions: Array,
            truncations: Array,
            aux: PyTree,
            carry: PyTree,
        ) -> tuple[Array, tuple[PyTree, Array]]:
            (_, dist), variables = self.network.apply(
                params,
                observations,
                done=dones,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )
            q_values = dist.preferences
            q_value = remove_feature_axis(
                jnp.take_along_axis(
                    q_values, add_feature_axis(actions), axis=-1
                )
            )
            target_q_value = aux["target_q_value"]
            td_error = (q_value - target_q_value) * (1.0 - truncations)
            loss = 0.5 * (td_error**2).mean()

            def apply(params: PyTree) -> PyTree:
                _, dist = self.network.apply(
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
                    q_values=q_values,
                    carry=carry,
                    variables=variables,
                )
            return loss, (variables, q_value)

        num_steps, num_envs = trajectory.rewards.shape

        sequence = trajectory.timestep.to_sequence()
        _, dist = self.network.apply(
            state.params,
            sequence.obs,
            done=sequence.done,
            carry=trajectory.carry,
            temperature=1.0,
        )
        q_values = remove_time_axis(dist.preferences)
        target_q_value = self.action_value_estimator(
            trajectory, q_values, self.gamma, self.q_lambda
        )

        batch = jax.tree.map(
            lambda leaf: leaf.reshape(
                leaf.shape[0], -1, self.num_minibatches, *leaf.shape[2:]
            ),
            (
                trajectory.observations,
                trajectory.dones,
                trajectory.actions,
                trajectory.truncations,
                {**trajectory.aux, "target_q_value": target_q_value},
            ),
        )
        initial_carry = jax.tree.map(
            lambda leaf: leaf.reshape(-1, self.num_minibatches, *leaf.shape[1:]),
            trajectory.initial_carry,
        )

        def minibatch_fn(
            state: RecurrentPQNState, indices: Array
        ) -> tuple[RecurrentPQNState, tuple]:
            observations, dones, actions, truncations, aux = jax.tree.map(
                lambda leaf: jax.vmap(
                    lambda block, index: block[:, index], in_axes=(1, 0)
                )(leaf, indices),
                batch,
            )
            carry = jax.tree.map(
                lambda leaf: jax.vmap(lambda block, index: block[index])(leaf, indices),
                initial_carry,
            )
            target_q_value = aux["target_q_value"]

            (loss, (variables, q_value)), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, observations, dones, actions, truncations, aux, carry)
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
                jax.random.split(key, num_envs // self.num_minibatches),
                self.num_minibatches,
            ).T
            state, _ = jax.lax.scan(minibatch_fn, state, minibatch_indices)

            return state, None

        keys = jax.random.split(key, self.update_epochs)
        state, _ = jax.lax.scan(epoch_fn, state, keys)

        return state.replace(step=state.step + trajectory.rewards.size)
