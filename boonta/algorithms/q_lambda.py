from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import canonicalize_dtype
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class QLambdaState:
    step: Array
    params: PyTree
    optimizer_state: optax.OptState = struct.field(
        metadata={"partition_spec": P("data")}
    )
    exploring: Array = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class QLambda:
    network: nn.Module
    exploration_schedule: optax.Schedule
    optimizer: optax.GradientTransformationExtraArgs
    gamma: float
    trace_lambda: float

    def init(self, key: Key, timestep: Timestep) -> tuple[QLambdaState, PyTree]:
        params = self.network.init(key, timestep.obs, temperature=1.0)
        num_envs, *_ = timestep.reward.shape
        state = QLambdaState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            params=params,
            optimizer_state=jax.vmap(lambda _: self.optimizer.init(params["params"]))(
                jnp.arange(num_envs)
            ),
            exploring=jnp.zeros(num_envs, bool),
        )
        return state, None

    def step(
        self,
        state: QLambdaState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[QLambdaState, PyTree, Array, PyTree]:
        dist = self.network.apply(
            state.params,
            timestep.obs,
            temperature=self.exploration_schedule(state.step) * temperature,
        )
        action = dist.sample(seed=key)
        return state, carry, action, {"q_values": dist.preferences}

    def update(
        self, state: QLambdaState, key: Key, trajectory: Trajectory
    ) -> QLambdaState:
        def q_value_fn(params, variables, observation, action):
            dist = self.network.apply(
                {**variables, "params": params},
                jax.tree.map(lambda leaf: leaf[None], observation),
                temperature=1.0,
            )
            return dist.preferences.squeeze(0)[action].astype(jnp.float32)

        def step_fn(state: QLambdaState, inputs) -> tuple[QLambdaState, None]:
            (
                observation,
                action,
                reward,
                terminated,
                truncated,
                done,
                next_observation,
                aux,
            ) = inputs
            values, grads = jax.vmap(
                jax.value_and_grad(q_value_fn), in_axes=(None, None, 0, 0)
            )(state.params["params"], state.params, observation, action)
            next_value = (
                self.network.apply(state.params, next_observation, temperature=1.0)
                .preferences.max(axis=-1)
                .astype(jnp.float32)
            )
            td_error = (
                reward + self.gamma * (1.0 - terminated) * next_value - values
            ) * (1.0 - truncated)
            decay = jnp.where(
                done | state.exploring, 0.0, self.gamma * self.trace_lambda
            )
            updates, optimizer_state = jax.vmap(
                lambda grads, optimizer_state, delta, decay: self.optimizer.update(
                    grads,
                    optimizer_state,
                    state.params["params"],
                    delta=delta,
                    decay=decay,
                )
            )(grads, state.optimizer_state, td_error, decay)
            updates = jax.tree.map(lambda leaf: leaf.mean(axis=0), updates)
            lox.log(
                {
                    "critic/q_value": values.mean(),
                    "critic/td_error": jnp.abs(td_error).mean(),
                }
            )
            return (
                state.replace(
                    params={
                        **state.params,
                        "params": optax.apply_updates(state.params["params"], updates),
                    },
                    optimizer_state=optimizer_state,
                    exploring=action != aux["q_values"].argmax(axis=-1),
                ),
                None,
            )

        state, _ = jax.lax.scan(
            step_fn,
            state,
            (
                trajectory.observations,
                trajectory.actions,
                trajectory.rewards.astype(jnp.float32),
                trajectory.terminations.astype(jnp.float32),
                trajectory.truncations.astype(jnp.float32),
                trajectory.dones,
                trajectory.next_observations,
                trajectory.aux,
            ),
        )
        return state.replace(step=state.step + trajectory.rewards.size)
