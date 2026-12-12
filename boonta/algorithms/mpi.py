from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.utils import Timestep, Transition, canonicalize_dtype, conditional_update, remove_batch_axis
from boonta.utils.typing import Array, Buffer, BufferState, Key, PyTree

from .action_value_estimators import td_lambda


class WorldModel(nn.Module):
    dynamics: nn.Module
    reward: nn.Module

    def __call__(self, obs: Array, action: Array) -> tuple[Array, Array]:
        inputs = jnp.concatenate([obs, action], axis=-1)
        following = obs + self.dynamics(inputs)
        reward = jnp.squeeze(self.reward(inputs), axis=-1)
        return following, reward


@struct.dataclass(frozen=True)
class MPIConfig:
    horizon: int
    gamma: float
    td_lambda: float
    world_model_updates: int
    policy_updates: int


@struct.dataclass(frozen=True)
class MPIState:
    step: Array
    params: PyTree
    critic_params: PyTree
    world_model_params: PyTree
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    world_model_optimizer_state: optax.OptState
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class MPI:
    cfg: MPIConfig
    actor: nn.Module
    critic: nn.Module
    world_model: WorldModel
    buffer: Buffer
    actor_optimizer: optax.GradientTransformation
    critic_optimizer: optax.GradientTransformation
    world_model_optimizer: optax.GradientTransformation
    auxiliary_losses: tuple[Callable, ...] = ()
    value_estimator: Callable = td_lambda

    def init(self, key: Key, timestep: Timestep) -> tuple[MPIState, PyTree]:
        actor_key, critic_key, world_model_key = jax.random.split(key, 3)
        params = self.actor.init(actor_key, timestep.obs, temperature=1.0)
        critic_params = self.critic.init(critic_key, timestep.obs)
        world_model_params = self.world_model.init(world_model_key, timestep.obs, timestep.action)
        return (
            MPIState(
                step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
                params=params,
                critic_params=critic_params,
                world_model_params=world_model_params,
                actor_optimizer_state=self.actor_optimizer.init(params["params"]),
                critic_optimizer_state=self.critic_optimizer.init(critic_params["params"]),
                world_model_optimizer_state=self.world_model_optimizer.init(world_model_params["params"]),
                buffer_state=self.buffer.init(
                    jax.tree.map(remove_batch_axis, Transition(first=timestep, second=timestep, aux={}))
                ),
            ),
            None,
        )

    def step(
        self,
        state: MPIState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[MPIState, PyTree, Array, PyTree]:
        dist = self.actor.apply(state.params, timestep.obs, temperature=temperature)
        return state, carry, dist.sample(seed=key), {}

    def update(self, state: MPIState, key: Key, transitions: Transition) -> MPIState:
        def sample_fn(state: MPIState, key: Key) -> Transition:
            batch = self.buffer.sample(state.buffer_state, key).experience
            return jax.tree.map(lambda leaf: jnp.squeeze(leaf, axis=1), batch)

        def values_fn(critic_params: PyTree, obs: Array) -> Array:
            return jnp.squeeze(self.critic.apply(critic_params, obs), axis=-1)

        def world_model_loss_fn(world_model_params: PyTree, batch: Transition) -> tuple[Array, dict]:
            # an episode's last transition shows the next episode's first observation, so it teaches no dynamics
            valid = 1.0 - (batch.second.terminated | batch.second.truncated).astype(jnp.float32)
            following, reward = self.world_model.apply(world_model_params, batch.first.obs, batch.second.action)
            terms = {
                "dynamics": jnp.sum(valid * jnp.mean((following - batch.second.obs) ** 2, axis=-1))
                / jnp.maximum(jnp.sum(valid), 1.0),
                "reward": jnp.mean((reward - batch.second.reward) ** 2),
            }
            return sum(terms.values()), terms

        def imagine_fn(params: PyTree, world_model_params: PyTree, obs: Array) -> tuple[Array, Array]:
            def act_fn(obs: Array, _) -> tuple[Array, tuple[Array, Array]]:
                action = self.actor.apply(params, obs, temperature=0.0).mean()
                following, reward = self.world_model.apply(world_model_params, obs, action)
                return following, (obs, reward)

            last, (observations, rewards) = jax.lax.scan(act_fn, obs, length=self.cfg.horizon)
            return jnp.concatenate([observations, last[None]], axis=0), rewards

        def actor_loss_fn(params: PyTree, state: MPIState, start: Array) -> tuple[Array, tuple[Array, Array]]:
            observations, rewards = imagine_fn(params, state.world_model_params, start)
            discounts = self.cfg.gamma ** jnp.arange(self.cfg.horizon + 1, dtype=jnp.float32)
            value = values_fn(state.critic_params, observations[-1])
            imagined_return = jnp.sum(discounts[:-1, None] * rewards, axis=0) + discounts[-1] * value
            return -jnp.mean(imagined_return), (observations, rewards)

        def critic_loss_fn(critic_params: PyTree, observations: Array, targets: Array) -> Array:
            return jnp.mean((values_fn(critic_params, observations[:-1]) - targets) ** 2)

        def world_model_update_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            (loss, terms), grads = jax.value_and_grad(world_model_loss_fn, has_aux=True)(
                state.world_model_params, sample_fn(state, key)
            )
            updates, optimizer_state = self.world_model_optimizer.update(
                grads["params"], state.world_model_optimizer_state, state.world_model_params["params"]
            )
            lox.log({"world_model/loss": loss, **{f"world_model/{name}": term for name, term in terms.items()}})
            return state.replace(
                world_model_params={
                    **state.world_model_params,
                    "params": optax.apply_updates(state.world_model_params["params"], updates),
                },
                world_model_optimizer_state=optimizer_state,
            ), None

        def policy_update_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            start = sample_fn(state, key).first.obs
            (loss, (observations, rewards)), grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(
                state.params, state, start
            )
            updates, actor_optimizer_state = self.actor_optimizer.update(
                grads["params"], state.actor_optimizer_state, state.params["params"]
            )

            observations, rewards = jax.lax.stop_gradient((observations, rewards))
            imagined = Transition(
                second=Timestep(
                    obs=observations[1:],
                    reward=rewards,
                    terminated=jnp.zeros_like(rewards, bool),
                    truncated=jnp.zeros_like(rewards, bool),
                ),
                aux={"value": values_fn(state.critic_params, observations[1:])},
            )
            targets = self.value_estimator(imagined, self.cfg.gamma, self.cfg.td_lambda)
            critic_loss, critic_grads = jax.value_and_grad(critic_loss_fn)(state.critic_params, observations, targets)
            critic_updates, critic_optimizer_state = self.critic_optimizer.update(
                critic_grads["params"], state.critic_optimizer_state, state.critic_params["params"]
            )
            lox.log(
                {
                    "actor/imagined_return": -loss,
                    "actor/imagined_reward": jnp.mean(rewards),
                    "critic/loss": critic_loss,
                    "critic/value": jnp.mean(targets),
                }
            )
            return state.replace(
                params={**state.params, "params": optax.apply_updates(state.params["params"], updates)},
                critic_params={
                    **state.critic_params,
                    "params": optax.apply_updates(state.critic_params["params"], critic_updates),
                },
                actor_optimizer_state=actor_optimizer_state,
                critic_optimizer_state=critic_optimizer_state,
            ), None

        transitions = jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), transitions.replace(carry=None))
        state = state.replace(buffer_state=self.buffer.add(state.buffer_state, transitions))
        world_model_key, policy_key = jax.random.split(key)
        updated, _ = jax.lax.scan(
            world_model_update_fn, state, jax.random.split(world_model_key, self.cfg.world_model_updates)
        )
        updated, _ = jax.lax.scan(policy_update_fn, updated, jax.random.split(policy_key, self.cfg.policy_updates))
        return conditional_update(updated, state, self.buffer.can_sample(state.buffer_state))
