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
from boonta.utils import conditional_update, remove_batch_axis
from boonta.utils.typing import Array, Buffer, BufferState, Key, PyTree


def _project_distribution(
    next_probs: Array,
    rewards: Array,
    terminated: Array,
    gamma: float,
    support: Array,
    vmin: float,
    vmax: float,
) -> Array:
    num_atoms = support.shape[0]
    delta_z = (vmax - vmin) / (num_atoms - 1)
    tz = jnp.clip(
        rewards[..., None] + gamma * (1.0 - terminated[..., None]) * support,
        vmin,
        vmax,
    )
    b = (tz - vmin) / delta_z
    lower = jnp.floor(b).astype(jnp.int32)
    upper = jnp.ceil(b).astype(jnp.int32)
    lower = jnp.where((upper > 0) & (lower == upper), lower - 1, lower)
    upper = jnp.where((lower < num_atoms - 1) & (lower == upper), upper + 1, upper)

    flat_probs = next_probs.reshape(-1, num_atoms)
    flat_lower = lower.reshape(-1, num_atoms)
    flat_upper = upper.reshape(-1, num_atoms)
    flat_b = b.reshape(-1, num_atoms)

    def scatter(probs: Array, li: Array, ui: Array, bi: Array) -> Array:
        proj = jnp.zeros((num_atoms,), dtype=probs.dtype)
        proj = proj.at[li].add(probs * (ui - bi))
        proj = proj.at[ui].add(probs * (bi - li))
        return proj

    projected = jax.vmap(scatter)(flat_probs, flat_lower, flat_upper, flat_b)
    return projected.reshape(next_probs.shape)


def _sample_noise_scales(
    key: Key, shape: tuple[int, ...], std_min: float, std_max: float, log_uniform: bool
) -> Array:
    if log_uniform and std_min > 0.0:
        return jnp.exp(
            jax.random.uniform(
                key, shape, minval=jnp.log(std_min), maxval=jnp.log(std_max)
            )
        )
    return jax.random.uniform(key, shape, minval=std_min, maxval=std_max)


@struct.dataclass(frozen=True)
class FastTD3State:
    update_step: Array
    params: PyTree
    critic_params: PyTree
    target_critic_params: PyTree
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    noise_scales: Array = struct.field(metadata={"partition_spec": P("data")})
    exploration_noise: Array = struct.field(metadata={"partition_spec": P("data")})
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class FastTD3:
    actor: nn.Module
    critic: nn.Module
    buffer: Buffer
    actor_optimizer: optax.GradientTransformation
    critic_optimizer: optax.GradientTransformation
    updates_per_step: int
    gamma: float
    tau: float
    policy_frequency: int = 2
    policy_noise: float = 0.1
    noise_clip: float = 0.5
    std_min: float = 0.05
    std_max: float = 0.8
    pink_octaves: int = 0
    log_uniform_noise: bool = True
    vmin: float = -10.0
    vmax: float = 10.0
    num_atoms: int = 101
    action_low: float = -1.0
    action_high: float = 1.0
    cdq: bool = True
    auxiliary_losses: tuple[Callable, ...] = ()
    reward_weight: float | Array = 1.0

    @property
    def network(self) -> nn.Module:
        return self.actor

    @property
    def support(self) -> Array:
        return jnp.linspace(self.vmin, self.vmax, self.num_atoms)

    def init(self, key: Key, timestep: Timestep) -> tuple[FastTD3State, PyTree]:
        actor_key, critic_key, noise_key, init_noise_key = jax.random.split(key, 4)

        actor_params = self.actor.init(actor_key, timestep.obs, temperature=0.0)
        action = self.actor.apply(actor_params, timestep.obs, temperature=0.0).sample(
            seed=jax.random.fold_in(actor_key, 1)
        )
        critic_params = self.critic.init(critic_key, timestep.obs, action)
        noise_scales = _sample_noise_scales(
            noise_key,
            timestep.reward.shape,
            self.std_min,
            self.std_max,
            self.log_uniform_noise,
        )
        octaves = max(1, self.pink_octaves)

        state = FastTD3State(
            update_step=jnp.array(0, dtype=jnp.int32),
            params=actor_params,
            critic_params=critic_params,
            target_critic_params=critic_params,
            actor_optimizer_state=self.actor_optimizer.init(actor_params["params"]),
            critic_optimizer_state=self.critic_optimizer.init(critic_params["params"]),
            noise_scales=noise_scales,
            exploration_noise=jax.random.normal(
                init_noise_key,
                (*action.shape, octaves),
                action.dtype,
            ),
            buffer_state=self.buffer.init(
                jax.tree.map(remove_batch_axis, (timestep, action, {}))
            ),
        )
        return state, None

    def step(
        self,
        state: FastTD3State,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[FastTD3State, PyTree, Array, PyTree]:
        action_key, noise_key, resample_key = jax.random.split(key, 3)
        fresh = _sample_noise_scales(
            resample_key,
            state.noise_scales.shape,
            self.std_min,
            self.std_max,
            self.log_uniform_noise,
        )
        noise_scales = jnp.where(timestep.done, fresh, state.noise_scales)

        dist = self.actor.apply(state.params, timestep.obs, temperature=0.0)
        target_action = dist.sample(seed=action_key)
        octaves = max(1, self.pink_octaves)
        poles = 1.0 - 0.5 ** jnp.arange(octaves, dtype=target_action.dtype)
        eps = jax.random.normal(
            noise_key, (*target_action.shape, octaves), target_action.dtype
        )
        advanced = poles * state.exploration_noise + jnp.sqrt(1.0 - poles**2) * eps
        noise_state = jnp.where(timestep.done[..., None, None], eps, advanced)
        noise = jnp.sum(noise_state, axis=-1) / jnp.sqrt(jnp.float32(octaves))
        scale = noise_scales[..., None] * temperature
        action = jnp.clip(
            jnp.where(temperature > 0, target_action + scale * noise, target_action),
            self.action_low,
            self.action_high,
        )
        return (
            state.replace(noise_scales=noise_scales, exploration_noise=noise_state),
            carry,
            action,
            {},
        )

    def update(
        self, state: FastTD3State, key: Key, trajectory: Trajectory
    ) -> FastTD3State:
        support = self.support

        def critic_loss_fn(
            critic_params: PyTree,
            state: FastTD3State,
            batch: Trajectory,
            key: Key,
        ) -> tuple[Array, tuple[PyTree, Array, Array, Array, Array]]:
            # an n-step return over the sampled window, n being its number of transitions
            obs0 = jax.tree.map(lambda leaf: leaf[0], batch.observations)
            act0 = batch.actions[0]
            next_obs = jax.tree.map(lambda leaf: leaf[-1], batch.timesteps.obs)
            rewards = batch.rewards
            terminated = batch.terminations.astype(rewards.dtype)
            truncated = batch.truncations.astype(rewards.dtype)
            done = jnp.clip(terminated + truncated, 0.0, 1.0)
            n_steps = rewards.shape[0]
            alive = jnp.concatenate(
                [jnp.ones_like(done[:1]), jnp.cumprod(1.0 - done[:-1], axis=0)],
                axis=0,
            )
            discounts = (
                self.gamma ** jnp.arange(n_steps, dtype=rewards.dtype)
            ).reshape((n_steps,) + (1,) * (rewards.ndim - 1))
            n_step_reward = jnp.sum(discounts * alive * rewards, axis=0)
            any_terminated = jnp.sum(alive * terminated, axis=0)
            any_truncated = jnp.sum(alive * truncated * (1.0 - terminated), axis=0)

            action_key, noise_key = jax.random.split(key)
            next_action = self.actor.apply(
                state.params, next_obs, temperature=0.0
            ).sample(seed=action_key)
            noise = jnp.clip(
                jax.random.normal(noise_key, next_action.shape, next_action.dtype)
                * self.policy_noise,
                -self.noise_clip,
                self.noise_clip,
            )
            next_action = jax.lax.stop_gradient(
                jnp.clip(next_action + noise, self.action_low, self.action_high)
            )

            next_logits = self.critic.apply(
                state.target_critic_params, next_obs, next_action
            )
            next_probs = jax.nn.softmax(next_logits, axis=-1)
            proj = jax.vmap(
                lambda probs: _project_distribution(
                    probs,
                    n_step_reward,
                    any_terminated,
                    self.gamma**n_steps,
                    support,
                    self.vmin,
                    self.vmax,
                )
            )(next_probs)
            if self.cdq:
                next_q = jnp.sum(next_probs * support, axis=-1)
                use_first = (next_q[0] < next_q[1])[..., None]
                target_probs = jnp.where(use_first, proj[0], proj[1])
            else:
                target_probs = jnp.mean(proj, axis=0)
            target_probs = jax.lax.stop_gradient(target_probs)

            logits, variables = self.critic.apply(
                critic_params,
                obs0,
                act0,
                mutable=True,
            )
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            per_step = -jnp.sum(target_probs[None] * log_probs, axis=-1)
            mask = 1.0 - any_truncated
            valid = jnp.maximum(jnp.sum(mask), 1.0)
            loss = jnp.sum(per_step * mask[None]) / valid
            q_value = jnp.sum(jax.nn.softmax(logits, axis=-1) * support, axis=-1)
            target_q = jnp.sum(target_probs * support, axis=-1)
            mean_q = jnp.mean(q_value, axis=0)
            td_error = target_q - mean_q
            q_mean = jnp.sum(mean_q * mask) / valid
            q_var = jnp.sum(((mean_q - q_mean) ** 2) * mask) / valid
            target_var = (
                jnp.sum(((target_q - jnp.sum(target_q * mask) / valid) ** 2) * mask)
                / valid
            )
            residual_var = (
                jnp.sum(((td_error - jnp.sum(td_error * mask) / valid) ** 2) * mask)
                / valid
            )
            explained_variance = 1.0 - residual_var / (target_var + 1e-8)
            abs_td_error = jnp.sum(jnp.abs(td_error) * mask) / valid
            return loss, (
                variables,
                q_mean,
                jnp.sqrt(jnp.maximum(q_var, 0.0)),
                explained_variance,
                abs_td_error,
            )

        def actor_loss_fn(
            params: PyTree, state: FastTD3State, batch: Trajectory, key: Key
        ) -> tuple[Array, tuple[PyTree, Array, Array]]:
            observations = jax.tree.map(lambda leaf: leaf[0], batch.observations)
            dist, variables = self.actor.apply(
                params, observations, temperature=0.0, mutable=True
            )
            action = dist.sample(seed=key)
            logits = self.critic.apply(state.critic_params, observations, action)
            q_values = jnp.sum(jax.nn.softmax(logits, axis=-1) * support, axis=-1)
            q_value = jnp.mean(q_values, axis=0)

            def apply(params: PyTree) -> PyTree:
                return self.actor.apply(params, observations, temperature=0.0)

            auxiliary = sum(
                (
                    auxiliary_loss(
                        params=params,
                        apply=apply,
                        observations=observations,
                        actions=batch.actions[0],
                        aux=jax.tree.map(lambda leaf: leaf[0], batch.aux),
                        dist=dist,
                        variables=variables,
                    )
                    for auxiliary_loss in self.auxiliary_losses
                ),
                0.0,
            )
            loss = jnp.mean(-self.reward_weight * q_value + auxiliary)
            return loss, (variables, jnp.mean(jnp.abs(action) > 0.95), q_value.mean())

        state = state.replace(
            buffer_state=self.buffer.add(state.buffer_state, trajectory)
        )

        def minibatch_fn(
            state: FastTD3State, batch: Trajectory, key: Key
        ) -> FastTD3State:
            critic_key, actor_key = jax.random.split(key)

            (
                (
                    critic_loss,
                    (variables, q_value, q_std, explained_variance, td_error),
                ),
                grads,
            ) = jax.value_and_grad(critic_loss_fn, has_aux=True, allow_int=True)(
                state.critic_params, state, batch, critic_key
            )
            updates, critic_optimizer_state = self.critic_optimizer.update(
                grads["params"],
                state.critic_optimizer_state,
                state.critic_params["params"],
            )
            variables = {
                name: variables.get(name, value)
                for name, value in state.critic_params.items()
            }
            critic_params = {
                **variables,
                "params": optax.apply_updates(state.critic_params["params"], updates),
            }
            update_step = state.update_step + 1
            state = state.replace(
                update_step=update_step,
                critic_params=critic_params,
                critic_optimizer_state=critic_optimizer_state,
            )

            (actor_loss, (actor_vars, saturation, actor_q)), actor_grads = (
                jax.value_and_grad(actor_loss_fn, has_aux=True, allow_int=True)(
                    state.params, state, batch, actor_key
                )
            )
            actor_updates, actor_optimizer_state = self.actor_optimizer.update(
                actor_grads["params"],
                state.actor_optimizer_state,
                state.params["params"],
            )
            actor_vars = {
                name: actor_vars.get(name, value)
                for name, value in state.params.items()
            }
            next_actor = state.replace(
                params={
                    **actor_vars,
                    "params": optax.apply_updates(
                        state.params["params"], actor_updates
                    ),
                },
                actor_optimizer_state=actor_optimizer_state,
            )
            do_actor = (update_step % self.policy_frequency) == 0
            state = conditional_update(next_actor, state, do_actor)

            state = state.replace(
                target_critic_params={
                    **state.critic_params,
                    "params": optax.incremental_update(
                        state.critic_params["params"],
                        state.target_critic_params["params"],
                        self.tau,
                    ),
                }
            )

            lox.log(
                {
                    "actor/loss": actor_loss,
                    "actor/q_value": actor_q,
                    "actor/saturation": saturation,
                    "actor/grad_norm": optax.tree.norm(actor_grads["params"]),
                    "critic/loss": critic_loss,
                    "critic/q_value": q_value,
                    "critic/q_std": q_std,
                    "critic/explained_variance": explained_variance,
                    "critic/td_error": td_error,
                    "critic/grad_norm": optax.tree.norm(grads["params"]),
                }
            )
            return state

        sample_key, update_key = jax.random.split(key)
        sample_keys = jax.random.split(sample_key, self.updates_per_step)
        update_keys = jax.random.split(update_key, self.updates_per_step)

        def draw(
            state: FastTD3State, keys: tuple[Key, Key]
        ) -> tuple[FastTD3State, None]:
            sample_key, update_key = keys
            batch = self.buffer.sample(state.buffer_state, sample_key)
            return minibatch_fn(state, batch, update_key), None

        updated, _ = jax.lax.scan(draw, state, (sample_keys, update_keys))
        return conditional_update(
            updated, state, self.buffer.can_sample(state.buffer_state)
        )
