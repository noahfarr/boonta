from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.buffer import Buffer, BufferState
from boonta.utils import (
    add_feature_axis,
    canonicalize_dtype,
    remove_feature_axis,
)
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class DQNState:
    step: Array
    params: PyTree
    target_params: PyTree
    optimizer_state: optax.OptState
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class DQN:
    network: nn.Module
    exploration_schedule: optax.Schedule
    buffer: Buffer
    optimizer: optax.GradientTransformation
    num_updates: int
    gamma: float
    tau: float
    auxiliary_losses: tuple[Callable, ...] = ()

    def init(self, key: Key, timestep: Timestep) -> tuple[DQNState, PyTree]:
        params = self.network.init(key, timestep.obs, temperature=1.0)
        action = self.network.apply(params, timestep.obs, temperature=1.0).sample(
            seed=jax.random.fold_in(key, 1)
        )

        state = DQNState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            target_params=params,
            optimizer_state=self.optimizer.init(params["params"]),
            buffer_state=self.buffer.init(timestep, action),
        )

        return state, None

    def step(
        self,
        state: DQNState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[DQNState, PyTree, Array, PyTree]:
        dist = self.network.apply(
            state.params,
            timestep.obs,
            temperature=self.exploration_schedule(state.step) * temperature,
        )
        action = dist.sample(seed=key)
        return state, carry, action, {}

    def update(
        self, state: DQNState, key: Key, trajectory: Trajectory
    ) -> tuple[DQNState, PyTree]:
        def loss_fn(
            params: PyTree, state: DQNState, trajectory: Trajectory
        ) -> tuple[Array, tuple[PyTree, Array, Array]]:
            (
                observations,
                next_observations,
                actions,
                rewards,
                terminations,
                truncations,
                aux,
            ) = jax.tree.map(
                lambda leaf: leaf.reshape(-1, *leaf.shape[2:]),
                (
                    trajectory.observations,
                    trajectory.next_observations,
                    trajectory.actions,
                    trajectory.rewards,
                    trajectory.terminations,
                    trajectory.truncations,
                    trajectory.aux,
                ),
            )
            next_q_values = self.network.apply(
                state.target_params, next_observations, temperature=1.0
            ).preferences
            target_q_value = rewards + self.gamma * (1.0 - terminations) * jnp.max(
                next_q_values, axis=-1
            )

            dist, variables = self.network.apply(
                params,
                observations,
                temperature=1.0,
                mutable=True,
            )
            q_values = dist.preferences
            q_value = remove_feature_axis(
                jnp.take_along_axis(q_values, add_feature_axis(actions), axis=-1)
            )
            td_error = (q_value - target_q_value) * (1.0 - truncations)
            loss = 0.5 * (td_error**2).mean()

            def apply(params: PyTree) -> PyTree:
                return self.network.apply(params, observations, temperature=1.0)

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    observations=observations,
                    actions=actions,
                    aux=aux,
                    dist=dist,
                    q_values=q_values,
                    variables=variables,
                )
            return loss, (variables, q_value, td_error)

        state = state.replace(
            buffer_state=self.buffer.add(state.buffer_state, trajectory),
            step=state.step + trajectory.rewards.size,
        )

        def minibatch_fn(
            state: DQNState, trajectory: Trajectory, key: Key
        ) -> tuple[DQNState, Array]:
            del key
            num_steps, batch_size, *_ = trajectory.rewards.shape

            (loss, (variables, q_value, td_error)), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, state, trajectory)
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
                target_params={
                    **params,
                    "params": optax.incremental_update(
                        params["params"], state.target_params["params"], self.tau
                    ),
                },
            )

            lox.log(
                {
                    "critic/loss": loss,
                    "critic/q_value": q_value.mean(),
                }
            )

            return state, (
                jnp.abs(td_error).reshape(num_steps, batch_size, -1).mean(axis=(0, 2))
            )

        def sample(state: DQNState, keys: tuple[Key, Key]) -> tuple[DQNState, PyTree]:
            sample_key, update_key = keys
            batch = self.buffer.sample(state.buffer_state, sample_key)
            state, td_error = minibatch_fn(state, batch.trajectory, update_key)
            return state, {"batch": batch, "td_error": td_error}

        def train(state: DQNState) -> tuple[DQNState, PyTree]:
            sample_key, update_key = jax.random.split(key)
            sample_keys = jax.random.split(sample_key, self.num_updates)
            update_keys = jax.random.split(update_key, self.num_updates)
            return jax.lax.scan(sample, state, (sample_keys, update_keys))

        def skip(state: DQNState) -> tuple[DQNState, PyTree]:
            batch = jax.tree.map(
                lambda leaf: jnp.zeros((self.num_updates, *leaf.shape), leaf.dtype),
                jax.eval_shape(self.buffer.sample, state.buffer_state, key),
            )
            td_error = jnp.zeros(
                (self.num_updates, self.buffer.batch_size),
                dtype=trajectory.rewards.dtype,
            )
            return state, {"batch": batch, "td_error": td_error}

        return jax.lax.cond(
            self.buffer.can_sample(state.buffer_state), train, skip, state
        )
