from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flashbax.buffers.prioritised_trajectory_buffer import (
    PrioritisedTrajectoryBufferSample,
)
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import (
    add_feature_axis,
    canonicalize_dtype,
    conditional_update,
    remove_batch_axis,
    remove_feature_axis,
    remove_time_axis,
)
from boonta.utils.typing import Array, Buffer, BufferState, Key, PyTree


@struct.dataclass(frozen=True)
class RecurrentDQNState:
    step: Array
    params: PyTree
    target_params: PyTree
    optimizer_state: optax.OptState
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class RecurrentDQN:
    network: nn.Module
    exploration_schedule: optax.Schedule
    buffer: Buffer
    optimizer: optax.GradientTransformation
    updates_per_step: int
    gamma: float
    tau: float
    auxiliary_losses: tuple[Callable, ...] = ()

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentDQNState, PyTree]:
        network_key, carry_key = jax.random.split(key)

        carry = self.network.initialize_carry(carry_key, (*timestep.reward.shape, 1))
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=1.0,
        )
        _, dist = self.network.apply(
            params,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=1.0,
        )
        action = remove_time_axis(dist.sample(seed=jax.random.fold_in(network_key, 1)))

        state = RecurrentDQNState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            target_params=params,
            optimizer_state=self.optimizer.init(params["params"]),
            buffer_state=self.buffer.init(
                jax.tree.map(remove_batch_axis, (timestep, action, {}))
            ),
        )

        return state, carry

    def step(
        self,
        state: RecurrentDQNState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[RecurrentDQNState, PyTree, Array, PyTree]:
        sequence = timestep.to_sequence()
        carry, dist = self.network.apply(
            state.params,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=self.exploration_schedule(state.step) * temperature,
        )
        action = dist.sample(seed=key)
        action = remove_time_axis(action)
        return state, carry, action, {}

    def update(
        self, state: RecurrentDQNState, key: Key, trajectory: Trajectory
    ) -> tuple[RecurrentDQNState, PyTree]:
        def loss_fn(
            params: PyTree,
            state: RecurrentDQNState,
            trajectory: Trajectory,
            key: Key,
        ) -> tuple[Array, tuple[PyTree, Array, Array]]:
            (
                observations,
                next_observations,
                dones,
                next_dones,
                actions,
                rewards,
                terminations,
                truncations,
                aux,
            ) = jax.tree.map(
                lambda leaf: jnp.swapaxes(leaf, 0, 1),
                (
                    trajectory.observations,
                    trajectory.next_observations,
                    trajectory.dones,
                    trajectory.next_dones,
                    trajectory.actions,
                    trajectory.rewards,
                    trajectory.terminations,
                    trajectory.truncations,
                    trajectory.aux,
                ),
            )

            batch_size, _, *num_agents = rewards.shape
            carry = self.network.initialize_carry(key, (batch_size, *num_agents, 1))

            _, next_dist = self.network.apply(
                state.target_params,
                next_observations,
                done=next_dones,
                carry=carry,
                temperature=1.0,
            )
            next_q_values = next_dist.preferences
            target_q_value = rewards + self.gamma * (1.0 - terminations) * jnp.max(
                next_q_values, axis=-1
            )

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
                jnp.take_along_axis(q_values, add_feature_axis(actions), axis=-1)
            )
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
            return loss, (variables, q_value, td_error)

        state = state.replace(
            buffer_state=self.buffer.add(
                state.buffer_state,
                jax.tree.map(
                    lambda leaf: jnp.swapaxes(leaf, 0, 1),
                    (
                        jax.tree.map(lambda leaf: leaf[:-1], trajectory.timesteps),
                        trajectory.actions,
                        trajectory.aux,
                    ),
                ),
            ),
            step=state.step + trajectory.rewards.size,
        )

        def minibatch_fn(
            state: RecurrentDQNState, trajectory: Trajectory, key: Key
        ) -> tuple[RecurrentDQNState, Array]:
            _, batch_size, *_ = trajectory.rewards.shape
            (loss, (variables, q_value, td_error)), grads = jax.value_and_grad(
                loss_fn, has_aux=True, allow_int=True
            )(state.params, state, trajectory, key)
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

            return state, jnp.abs(td_error).reshape(batch_size, -1).mean(axis=1)

        sample_key, update_key = jax.random.split(key)
        sample_keys = jax.random.split(sample_key, self.updates_per_step)
        update_keys = jax.random.split(update_key, self.updates_per_step)

        def draw(
            state: RecurrentDQNState, keys: tuple[Key, Key]
        ) -> tuple[RecurrentDQNState, PyTree]:
            sample_key, update_key = keys
            batch = self.buffer.sample(state.buffer_state, sample_key)
            timesteps, actions, aux = jax.tree.map(
                lambda leaf: jnp.swapaxes(leaf, 0, 1),
                batch.experience,
            )
            trajectory = Trajectory(
                timesteps=timesteps,
                actions=jax.tree.map(lambda leaf: leaf[:-1], actions),
                aux=jax.tree.map(lambda leaf: leaf[:-1], aux),
            )
            state, td_error = minibatch_fn(state, trajectory, update_key)
            step_aux = {"td_error": td_error, "trajectory": trajectory}
            if isinstance(batch, PrioritisedTrajectoryBufferSample):
                step_aux["indices"] = batch.indices
                step_aux["probabilities"] = batch.probabilities
            return state, step_aux

        updated, aux = jax.lax.scan(draw, state, (sample_keys, update_keys))
        return (
            conditional_update(
                updated, state, self.buffer.can_sample(state.buffer_state)
            ),
            aux,
        )
