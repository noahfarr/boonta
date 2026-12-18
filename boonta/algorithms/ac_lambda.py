from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.utils import remove_feature_axis
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class ACLambdaState:
    params: PyTree
    actor_optimizer_state: optax.OptState = struct.field(
        metadata={"partition_spec": P("data")}
    )
    critic_optimizer_state: optax.OptState = struct.field(
        metadata={"partition_spec": P("data")}
    )


@dataclass
class ACLambda:
    network: nn.Module
    actor_optimizer: optax.GradientTransformationExtraArgs
    critic_optimizer: optax.GradientTransformationExtraArgs
    gamma: float
    trace_lambda: float
    entropy_coefficient: float

    def init(self, key: Key, timestep: Timestep) -> tuple[ACLambdaState, PyTree]:
        params = self.network.init(key, timestep.obs, temperature=1.0)
        num_envs, *_ = timestep.reward.shape
        environments = jnp.arange(num_envs)
        state = ACLambdaState(
            params=params,
            actor_optimizer_state=jax.vmap(
                lambda _: self.actor_optimizer.init(params["params"])
            )(environments),
            critic_optimizer_state=jax.vmap(
                lambda _: self.critic_optimizer.init(params["params"])
            )(environments),
        )
        return state, None

    def step(
        self,
        state: ACLambdaState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[ACLambdaState, PyTree, Array, PyTree]:
        dist, _ = self.network.apply(
            state.params, timestep.obs, temperature=temperature
        )
        return state, carry, dist.sample(seed=key), {}

    def update(
        self, state: ACLambdaState, key: Key, trajectory: Trajectory
    ) -> ACLambdaState:
        def forward_fn(params, variables, observation, action):
            dist, value = self.network.apply(
                {**variables, "params": params},
                jax.tree.map(lambda leaf: leaf[None], observation),
                temperature=1.0,
            )
            outputs = (
                dist.log_prob(action[None]).sum().astype(jnp.float32),
                dist.entropy().sum().astype(jnp.float32),
                value.sum().astype(jnp.float32),
            )
            return outputs, outputs

        def step_fn(state: ACLambdaState, inputs) -> tuple[ACLambdaState, None]:
            (
                observation,
                action,
                reward,
                terminated,
                truncated,
                done,
                next_observation,
            ) = inputs
            (log_prob_grads, entropy_grads, value_grads), (log_prob, entropy, value) = (
                jax.vmap(
                    jax.jacrev(forward_fn, has_aux=True), in_axes=(None, None, 0, 0)
                )(state.params["params"], state.params, observation, action)
            )
            _, next_value = self.network.apply(
                state.params, next_observation, temperature=1.0
            )
            next_value = remove_feature_axis(next_value).astype(jnp.float32)
            td_error = (
                reward + self.gamma * (1.0 - terminated) * next_value - value
            ) * (1.0 - truncated)
            trace_decay = jnp.where(done, 0.0, self.gamma * self.trace_lambda)

            trace_decay = jnp.where(done, 0.0, self.gamma * self.trace_lambda)

            actor_updates, actor_optimizer_state = jax.vmap(
                lambda grads, entropy_grads, optimizer_state, td_error, trace_decay: (
                    self.actor_optimizer.update(
                        grads,
                        optimizer_state,
                        state.params["params"],
                        td_error=td_error,
                        trace_decay=trace_decay,
                        auxiliary_grads=jax.tree.map(
                            lambda leaf: self.entropy_coefficient * leaf, entropy_grads
                        ),
                    )
                )
            )(
                log_prob_grads,
                entropy_grads,
                state.actor_optimizer_state,
                td_error,
                trace_decay,
            )
            critic_updates, critic_optimizer_state = jax.vmap(
                lambda grads, optimizer_state, td_error, trace_decay: (
                    self.critic_optimizer.update(
                        grads,
                        optimizer_state,
                        state.params["params"],
                        td_error=td_error,
                        trace_decay=trace_decay,
                    )
                )
            )(value_grads, state.critic_optimizer_state, td_error, trace_decay)

            updates = jax.tree.map(
                lambda actor_update, critic_update: (actor_update + critic_update).mean(
                    axis=0
                ),
                actor_updates,
                critic_updates,
            )
            params = optax.apply_updates(state.params["params"], updates)

            lox.log(
                {
                    "actor/log_prob": log_prob.mean(),
                    "actor/entropy": entropy.mean(),
                    "critic/value": value.mean(),
                    "critic/td_error": jnp.abs(td_error).mean(),
                }
            )
            return (
                state.replace(
                    params={**state.params, "params": params},
                    actor_optimizer_state=actor_optimizer_state,
                    critic_optimizer_state=critic_optimizer_state,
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
            ),
        )
        return state
