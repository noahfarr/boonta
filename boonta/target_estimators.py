import jax
import jax.numpy as jnp

from boonta.utils.typing import Array

from .trajectory import Trajectory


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

    def scan_fn(carry: tuple, x: tuple) -> tuple:
        advantage, next_value = carry
        reward, terminated, truncated, value, rho, c = x
        delta = rho * (reward + gamma * (1.0 - terminated) * next_value - value)
        delta *= 1.0 - truncated
        advantage = (
            delta
            + gamma
            * gae_lambda
            * c
            * (1.0 - terminated)
            * (1.0 - truncated)
            * advantage
        )
        return (advantage, value), advantage

    _, advantages = jax.lax.scan(
        scan_fn,
        (jnp.zeros_like(bootstrap), bootstrap),
        (
            rewards,
            trajectory.terminations,
            trajectory.truncations,
            values,
            rho,
            c,
        ),
        reverse=True,
    )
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
    terminated = trajectory.terminations
    truncated = trajectory.truncations

    def scan_fn(carry: tuple, x: tuple) -> tuple:
        lambda_returns, next_q_value = carry
        reward, terminated, truncated, q_values = x
        td_target = reward + gamma * (1.0 - terminated) * next_q_value
        delta = lambda_returns - next_q_value
        lambda_returns = td_target + gamma * lam * (1.0 - terminated) * delta
        q_value = jnp.max(q_values, axis=-1)
        lambda_returns = jnp.where(truncated, q_value, lambda_returns)
        return (lambda_returns, q_value), lambda_returns

    next_q_value = jnp.max(q_values, axis=-1)
    _, target_q_value = jax.lax.scan(
        scan_fn,
        (next_q_value, next_q_value),
        (reward, terminated, truncated, aux_q_values),
        reverse=True,
    )
    return target_q_value


def _lambda_returns(
    reward: Array,
    value: Array,
    terminated: Array,
    truncated: Array,
    gamma: float,
    td_lambda: float,
) -> Array:
    dtype = jnp.result_type(reward, value, jnp.float32)
    reward = reward.astype(dtype)
    value = value.astype(dtype)

    def scan_fn(carry: tuple, x: tuple) -> tuple[tuple, Array]:
        lambda_return, cut = carry
        reward, value, terminated, truncated = x
        bootstrap = jnp.where(
            cut, value, td_lambda * lambda_return + (1.0 - td_lambda) * value
        )
        lambda_return = reward + gamma * (1.0 - terminated) * bootstrap
        return (lambda_return, truncated), lambda_return

    last_value = jnp.take(value, -1, axis=0)
    _, target_values = jax.lax.scan(
        scan_fn,
        (last_value, jnp.zeros_like(last_value, bool)),
        (reward, value, terminated, truncated),
        reverse=True,
    )
    return target_values


def td_lambda(trajectory: Trajectory, gamma: float, td_lambda: float) -> Array:
    return _lambda_returns(
        trajectory.rewards,
        trajectory.aux["value"],
        trajectory.terminations,
        trajectory.truncations,
        gamma,
        td_lambda,
    )


def soft_td_lambda(trajectory: Trajectory, gamma: float, td_lambda: float) -> Array:
    return _lambda_returns(
        trajectory.aux["soft_reward"],
        trajectory.aux["value"],
        trajectory.terminations,
        trajectory.truncations,
        gamma,
        td_lambda,
    )
