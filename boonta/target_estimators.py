import jax
import jax.numpy as jnp

from boonta.utils.typing import Array

from .trajectory import Trajectory


def _compose(
    previous: tuple[Array, Array], current: tuple[Array, Array]
) -> tuple[Array, Array]:
    previous_discount, previous_value = previous
    discount, value = current
    return discount * previous_discount, discount * previous_value + value


def generalized_advantage_estimator(
    trajectory: Trajectory,
    values: Array,
    bootstrap: Array,
    gamma: float,
    gae_lambda: float,
    rho: Array | float = 1.0,
    c: Array | float = 1.0,
) -> tuple[Array, Array]:
    rewards = trajectory.rewards
    dtype = jnp.result_type(values, bootstrap, rewards, jnp.float32)
    rewards, values, bootstrap = (
        rewards.astype(dtype),
        values.astype(dtype),
        bootstrap.astype(dtype),
    )
    rho = jnp.broadcast_to(jnp.asarray(rho, dtype), values.shape)
    c = jnp.broadcast_to(jnp.asarray(c, dtype), values.shape)

    next_values = jnp.concatenate([values[1:], bootstrap[None]], axis=0)
    not_terminated = (1.0 - trajectory.terminations).astype(dtype)
    not_truncated = (1.0 - trajectory.truncations).astype(dtype)
    deltas = (
        rho * (rewards + gamma * not_terminated * next_values - values) * not_truncated
    )
    discounts = gamma * gae_lambda * c * not_terminated * not_truncated

    _, advantages = jax.lax.associative_scan(
        _compose,
        (discounts[::-1], deltas[::-1]),
        axis=0,
    )
    advantages = advantages[::-1]
    return advantages, advantages + values


def group_relative_advantage_estimator(
    trajectory: Trajectory, gamma: float, group_size: int
) -> tuple[Array, Array]:
    num_steps, num_envs = trajectory.rewards.shape
    dtype = jnp.result_type(trajectory.rewards, jnp.float32)
    rewards = trajectory.rewards.astype(dtype)
    dones = trajectory.next_dones

    episode_mask = (jnp.cumsum(dones, axis=0) - dones == 0).astype(dtype)
    discounts = gamma ** jnp.arange(num_steps, dtype=dtype)
    returns = discounts @ (rewards * episode_mask)

    groups = returns.reshape(num_envs // group_size, group_size)
    mean = groups.mean(axis=1, keepdims=True)
    std = groups.std(axis=1, keepdims=True)
    advantages = ((groups - mean) / (std + 1e-8)).reshape(-1)
    return jnp.broadcast_to(advantages, episode_mask.shape), episode_mask


def q_lambda(
    trajectory: Trajectory, q_values: Array, gamma: float, lam: float
) -> Array:
    dtype = jnp.result_type(
        trajectory.rewards, trajectory.aux["q_values"], q_values, jnp.float32
    )
    reward = trajectory.rewards.astype(dtype)
    aux_q_values = trajectory.aux["q_values"].astype(dtype)
    q_values = q_values.astype(dtype)
    alive = (1.0 - trajectory.terminations).astype(dtype)
    truncated = trajectory.truncations

    q_value = jnp.max(aux_q_values, axis=-1)
    bootstrap = jnp.max(q_values, axis=-1)
    next_q_value = jnp.concatenate([q_value[1:], bootstrap[None]], axis=0)
    discounts = jnp.where(truncated, jnp.asarray(0.0, dtype), gamma * lam * alive)
    terms = jnp.where(
        truncated, q_value, reward + gamma * (1.0 - lam) * alive * next_q_value
    )

    cumulative_discounts, cumulative_terms = jax.lax.associative_scan(
        _compose,
        (discounts[::-1], terms[::-1]),
        axis=0,
    )
    return (cumulative_terms + cumulative_discounts * bootstrap)[::-1]


def soft_td_lambda(trajectory: Trajectory, gamma: float, td_lambda: float) -> Array:
    dtype = jnp.result_type(
        trajectory.aux["soft_reward"], trajectory.aux["value"], jnp.float32
    )
    soft_reward = trajectory.aux["soft_reward"].astype(dtype)
    value = trajectory.aux["value"].astype(dtype)
    alive = (1.0 - trajectory.terminations).astype(dtype)
    truncated = trajectory.truncations

    next_truncated = jnp.concatenate(
        [truncated[1:], jnp.zeros_like(truncated[-1:])], axis=0
    )
    discounts = jnp.where(
        next_truncated, jnp.asarray(0.0, dtype), gamma * td_lambda * alive
    )
    terms = soft_reward + gamma * alive * jnp.where(
        next_truncated, value, (1.0 - td_lambda) * value
    )

    cumulative_discounts, cumulative_terms = jax.lax.associative_scan(
        _compose,
        (discounts[::-1], terms[::-1]),
        axis=0,
    )
    return (cumulative_terms + cumulative_discounts * value[-1])[::-1]
