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
    termination: nn.Module

    def __call__(self, obs: Array, action: Array) -> tuple[Array, Array, Array]:
        following = obs + self.dynamics(jnp.concatenate([obs, action], axis=-1))
        reward = self.reward(jnp.concatenate([obs, action, following], axis=-1))
        termination = self.termination(following)
        return following, jnp.squeeze(reward, axis=-1), jnp.squeeze(termination, axis=-1)


@struct.dataclass(frozen=True)
class MPIConfig:
    horizon: int
    window: int
    gamma: float
    td_lambda: float
    ensemble_size: int
    penalty: float
    scale_decay: float
    world_model_updates: int
    policy_updates: int
    num_imagined: int
    critic_epochs: int
    critic_minibatches: int


@struct.dataclass(frozen=True)
class MPIState:
    step: Array
    params: PyTree
    critic_params: PyTree
    world_model_params: PyTree
    scale: Array
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    world_model_optimizer_state: optax.OptState
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@struct.dataclass(frozen=True)
class Imagination:
    obs: Array
    rewards: Array
    terminations: Array
    survivals: Array
    disagreements: Array


def _members(x: Array, size: int) -> Array:
    return jnp.broadcast_to(x, (size, *jnp.shape(x)))


def _merge(leaf: Array) -> Array:
    outer, inner, *rest = jnp.shape(leaf)
    return jnp.reshape(leaf, (outer * inner, *rest))


def _time_major(window: Transition) -> Transition:
    return jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), window)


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

    def __post_init__(self):
        self.ensemble = nn.vmap(
            WorldModel,
            in_axes=0,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=self.cfg.ensemble_size,
        )(
            dynamics=self.world_model.dynamics,
            reward=self.world_model.reward,
            termination=self.world_model.termination,
        )

    def init(self, key: Key, timestep: Timestep) -> tuple[MPIState, PyTree]:
        actor_key, critic_key, world_model_key = jax.random.split(key, 3)
        obs, action = timestep.obs, timestep.action
        *_, width = jnp.shape(obs)
        size = self.cfg.ensemble_size
        params = self.actor.init(actor_key, obs, temperature=1.0)
        critic_params = self.critic.init(critic_key, obs)
        world_model_params = self.ensemble.init(world_model_key, _members(obs, size), _members(action, size))
        return (
            MPIState(
                step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
                params=params,
                critic_params=critic_params,
                world_model_params=world_model_params,
                scale=jnp.ones(width, dtype=jnp.float32),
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
        size = self.cfg.ensemble_size

        def values_fn(critic_params: PyTree, obs: Array) -> Array:
            return jnp.squeeze(self.critic.apply(critic_params, obs), axis=-1)

        def mean_fn(error: Array, weight: Array) -> Array:
            weight = jnp.broadcast_to(weight, jnp.shape(error))
            return jnp.sum(weight * error) / jnp.maximum(jnp.sum(weight), 1.0)

        def masks_fn(window: Transition) -> tuple[Array, Array]:
            done = (window.second.terminated | window.second.truncated).astype(jnp.float32)
            alive = jnp.concatenate([jnp.ones_like(done[:1]), jnp.cumprod(1.0 - done, axis=0)[:-1]], axis=0)
            return alive, alive * (1.0 - done)

        def scale_fn(scale: Array, window: Transition) -> Array:
            done = window.second.terminated | window.second.truncated
            weight = (1.0 - done.astype(jnp.float32))[..., None]
            change = window.second.obs - window.first.obs
            total = jnp.sum(weight)
            count = jnp.maximum(total, 1.0)
            average = jnp.sum(weight * change, axis=(0, 1)) / count
            variance = jnp.sum(weight * (change - average) ** 2, axis=(0, 1)) / count
            variance = jnp.maximum(variance, 1e-3 * jnp.mean(variance)) + 1e-8
            decay = jnp.where(total > 1.0, self.cfg.scale_decay, 1.0)
            return decay * scale + (1.0 - decay) * variance

        def world_model_loss_fn(world_model_params: PyTree, scale: Array, window: Transition) -> tuple[Array, dict]:
            first, second = window.first, window.second
            alive, settled = masks_fn(window)

            def rollout_fn(obs: Array, action: Array) -> tuple[Array, tuple]:
                prediction = self.ensemble.apply(world_model_params, obs, _members(action, size))
                following, *_ = prediction
                return following, prediction

            _, (predictions, rewards, terminations) = jax.lax.scan(
                rollout_fn, _members(first.obs[0], size), second.action
            )
            terminated = second.terminated[:, None].astype(jnp.float32)
            terms = {
                "observation": mean_fn(
                    jnp.mean((predictions - second.obs[:, None]) ** 2 / scale, axis=-1), settled[:, None]
                ),
                "reward": mean_fn((rewards - second.reward[:, None]) ** 2, alive[:, None]),
                "termination": mean_fn(optax.sigmoid_binary_cross_entropy(terminations, terminated), alive[:, None]),
            }
            return sum(terms.values()), terms

        def starts_fn(state: MPIState, key: Key) -> Transition:
            shape = jax.eval_shape(lambda: self.buffer.sample(state.buffer_state, key).experience.second.reward)
            batch, length = shape.shape
            count = -(-self.cfg.num_imagined // (batch * length))
            windows = jax.vmap(lambda key: self.buffer.sample(state.buffer_state, key).experience)(
                jax.random.split(key, count)
            )
            return jax.tree.map(_merge, windows)

        def imagine_fn(params: PyTree, state: MPIState, obs: Array, key: Key) -> Imagination:
            def act_fn(carry: tuple, key: Key) -> tuple:
                obs, survival = carry
                action = self.actor.apply(params, obs, temperature=0.0).sample(seed=key)
                following, reward, termination = self.ensemble.apply(
                    state.world_model_params, _members(obs, size), _members(action, size)
                )
                spread = jnp.var(following, axis=0) / state.scale
                disagreement = jnp.mean(jnp.sqrt(spread + 1e-8), axis=-1)
                reward = jnp.mean(reward, axis=0) - self.cfg.penalty * disagreement
                termination = jnp.mean(jax.nn.sigmoid(termination), axis=0)
                following = jnp.mean(following, axis=0)
                return (following, survival * (1.0 - termination)), (obs, reward, termination, survival, disagreement)

            survival = jnp.ones(jnp.shape(obs)[:-1])
            (last, last_survival), (observations, rewards, terminations, survivals, disagreements) = jax.lax.scan(
                jax.checkpoint(act_fn), (obs, survival), jax.random.split(key, self.cfg.horizon)
            )
            return Imagination(
                obs=jnp.concatenate([observations, last[None]], axis=0),
                rewards=rewards,
                terminations=terminations,
                survivals=jnp.concatenate([survivals, last_survival[None]], axis=0),
                disagreements=disagreements,
            )

        def actor_loss_fn(
            params: PyTree, state: MPIState, window: Transition, key: Key
        ) -> tuple[Array, tuple[Array, Imagination]]:
            start = _merge(window.first.obs)[: self.cfg.num_imagined]
            imagination = imagine_fn(params, state, start, key)
            values = values_fn(state.critic_params, imagination.obs[-1])
            discounts = self.cfg.gamma ** jnp.arange(self.cfg.horizon + 1, dtype=jnp.float32)
            survivals = imagination.survivals
            imagined_return = jnp.sum(discounts[:-1, None] * survivals[:-1] * imagination.rewards, axis=0)
            imagined_return = jnp.mean(imagined_return + discounts[-1] * survivals[-1] * values)
            loss = -imagined_return

            dist, variables = self.actor.apply(params, start, temperature=1.0, mutable=True)

            def apply(params: PyTree) -> PyTree:
                return self.actor.apply(params, start, temperature=1.0)

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(params=params, apply=apply, transitions=window, dist=dist, variables=variables)
            return loss, (imagined_return, imagination)

        def critic_loss_fn(critic_params: PyTree, obs: Array, targets: Array) -> Array:
            values = values_fn(critic_params, obs[:-1])
            return jnp.mean(jnp.sum((values - targets) ** 2, axis=0))

        def world_model_minibatch_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            window = _time_major(self.buffer.sample(state.buffer_state, key).experience)
            scale = scale_fn(state.scale, window)
            (loss, terms), grads = jax.value_and_grad(world_model_loss_fn, has_aux=True)(
                state.world_model_params, scale, window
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
                scale=scale,
                world_model_optimizer_state=optimizer_state,
            ), None

        def policy_minibatch_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            sample_key, imagine_key, shuffle_key = jax.random.split(key, 3)
            window = starts_fn(state, sample_key)
            (_, (imagined_return, imagination)), grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(
                state.params, state, window, imagine_key
            )
            updates, actor_optimizer_state = self.actor_optimizer.update(
                grads["params"], state.actor_optimizer_state, state.params["params"]
            )
            imagination = jax.lax.stop_gradient(imagination)
            values = values_fn(state.critic_params, imagination.obs)
            imagined = Transition(
                second=Timestep(
                    obs=imagination.obs[1:],
                    reward=imagination.rewards,
                    terminated=imagination.terminations,
                    truncated=jnp.zeros_like(imagination.terminations, bool),
                ),
                aux={"value": values[1:]},
            )
            targets = self.value_estimator(imagined, self.cfg.gamma, self.cfg.td_lambda)
            minibatch_size = self.cfg.num_imagined // self.cfg.critic_minibatches

            def critic_minibatch_fn(carry: tuple, indices: Array) -> tuple[tuple, Array]:
                critic_params, critic_optimizer_state = carry
                loss, grads = jax.value_and_grad(critic_loss_fn)(
                    critic_params, imagination.obs[:, indices], targets[:, indices]
                )
                updates, critic_optimizer_state = self.critic_optimizer.update(
                    grads["params"], critic_optimizer_state, critic_params["params"]
                )
                critic_params = {**critic_params, "params": optax.apply_updates(critic_params["params"], updates)}
                return (critic_params, critic_optimizer_state), loss

            def critic_epoch_fn(carry: tuple, key: Key) -> tuple[tuple, Array]:
                order = jax.random.permutation(key, self.cfg.num_imagined)
                order = order[: minibatch_size * self.cfg.critic_minibatches]
                return jax.lax.scan(
                    critic_minibatch_fn, carry, jnp.reshape(order, (self.cfg.critic_minibatches, minibatch_size))
                )

            (critic_params, critic_optimizer_state), critic_losses = jax.lax.scan(
                critic_epoch_fn,
                (state.critic_params, state.critic_optimizer_state),
                jax.random.split(shuffle_key, self.cfg.critic_epochs),
            )
            lox.log(
                {
                    "actor/imagined_return": imagined_return,
                    "actor/imagined_reward": jnp.mean(imagination.rewards),
                    "actor/disagreement": jnp.mean(imagination.disagreements),
                    "actor/survival": jnp.mean(imagination.survivals[-1]),
                    "critic/loss": jnp.mean(critic_losses),
                    "critic/value": jnp.mean(targets),
                }
            )
            return state.replace(
                params={**state.params, "params": optax.apply_updates(state.params["params"], updates)},
                critic_params=critic_params,
                actor_optimizer_state=actor_optimizer_state,
                critic_optimizer_state=critic_optimizer_state,
            ), None

        transitions = jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), transitions.replace(carry=None))
        state = state.replace(buffer_state=self.buffer.add(state.buffer_state, transitions))
        world_model_key, policy_key = jax.random.split(key)
        updated, _ = jax.lax.scan(
            world_model_minibatch_fn, state, jax.random.split(world_model_key, self.cfg.world_model_updates)
        )
        updated, _ = jax.lax.scan(policy_minibatch_fn, updated, jax.random.split(policy_key, self.cfg.policy_updates))
        return conditional_update(updated, state, self.buffer.can_sample(state.buffer_state))
