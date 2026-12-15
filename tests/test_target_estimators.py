import jax.numpy as jnp
import numpy as np
import pytest

from boonta import Timestep, Trajectory
from boonta.target_estimators import (
    generalized_advantage_estimator,
    group_relative_advantage_estimator,
    q_lambda,
    soft_td_lambda,
)


def pad(leaf):
    return jnp.concatenate([jnp.zeros_like(leaf[:1]), leaf], axis=0)


def reference_advantages(reward, values, bootstrap, terminated, truncated, rho, c):
    gamma, gae_lambda = 0.9, 0.8
    advantages = np.zeros_like(values)
    advantage, next_value = np.zeros_like(bootstrap), bootstrap
    for index in reversed(range(len(values))):
        alive = (1.0 - terminated[index]) * (1.0 - truncated[index])
        delta = rho[index] * (
            reward[index]
            + gamma * (1.0 - terminated[index]) * next_value
            - values[index]
        )
        delta = delta * (1.0 - truncated[index])
        advantage = delta + gamma * gae_lambda * c[index] * alive * advantage
        advantages[index] = advantage
        next_value = values[index]
    return advantages


@pytest.mark.parametrize("weighted", [False, True], ids=["gae", "vtrace"])
def test_generalized_advantage_estimator_follows_the_recursion(weighted):
    generator = np.random.default_rng(0)
    num_steps, num_envs = 6, 3
    shape = (num_steps, num_envs)
    reward, values = generator.normal(size=shape), generator.normal(size=shape)
    bootstrap = generator.normal(size=(num_envs,))
    terminated = generator.random(shape) < 0.2
    truncated = (generator.random(shape) < 0.2) & ~terminated
    rho, c = (
        generator.uniform(0.5, 1.5, shape) if weighted else np.ones(shape)
        for _ in range(2)
    )
    timesteps = Timestep(
        obs=jnp.zeros((num_steps + 1, num_envs)),
        reward=pad(jnp.asarray(reward, jnp.float32)),
        terminated=pad(jnp.asarray(terminated)),
        truncated=pad(jnp.asarray(truncated)),
    )

    advantages, returns = generalized_advantage_estimator(
        Trajectory(timesteps=timesteps, actions=None, aux=None),
        jnp.asarray(values, jnp.float32),
        jnp.asarray(bootstrap, jnp.float32),
        0.9,
        0.8,
        rho=jnp.asarray(rho, jnp.float32),
        c=jnp.asarray(c, jnp.float32),
    )

    expected = reference_advantages(
        reward, values, bootstrap, terminated, truncated, rho, c
    )
    np.testing.assert_allclose(advantages, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(returns, expected + values, rtol=1e-5, atol=1e-6)


def test_every_target_estimator_accumulates_bf16_inputs_in_fp32():
    num_steps, num_envs, num_actions = 4, 2, 3
    padded = (num_steps + 1, num_envs)
    timesteps = Timestep(
        obs=jnp.zeros(padded),
        reward=jnp.ones(padded, jnp.bfloat16),
        terminated=jnp.zeros(padded, bool),
        truncated=jnp.zeros(padded, bool),
    )
    trajectory = Trajectory(
        timesteps=timesteps,
        actions=None,
        aux={
            "q_values": jnp.ones((num_steps, num_envs, num_actions), jnp.bfloat16),
            "soft_reward": jnp.ones((num_steps, num_envs), jnp.bfloat16),
            "value": jnp.ones((num_steps, num_envs), jnp.bfloat16),
        },
    )

    advantages, returns = generalized_advantage_estimator(
        trajectory,
        jnp.ones((num_steps, num_envs), jnp.bfloat16),
        jnp.ones((num_envs,), jnp.bfloat16),
        0.99,
        0.95,
    )
    grpo_advantages, mask = group_relative_advantage_estimator(
        trajectory, 0.99, group_size=2
    )
    q_targets = q_lambda(
        trajectory, jnp.ones((num_envs, num_actions), jnp.bfloat16), 0.99, 0.8
    )
    soft_targets = soft_td_lambda(trajectory, 0.99, 0.8)

    assert advantages.dtype == returns.dtype == jnp.float32
    assert grpo_advantages.dtype == mask.dtype == jnp.float32
    assert q_targets.dtype == soft_targets.dtype == jnp.float32


def test_group_relative_advantage_estimator_normalizes_masked_returns_within_each_group():
    gamma = 0.5
    rewards = jnp.asarray(
        [
            [1.0, 2.0, 3.0, 3.0],
            [2.0, 0.0, 1.0, 1.0],
            [99.0, 4.0, 0.0, 0.0],
            [99.0, 0.0, 0.0, 0.0],
        ],
        jnp.float32,
    )
    terminated = jnp.asarray(
        [
            [False, False, False, False],
            [True, False, False, False],
            [False, False, True, True],
            [False, True, False, False],
        ]
    )
    timesteps = Timestep(
        obs=jnp.zeros((5, 4)),
        reward=pad(rewards),
        terminated=pad(terminated),
        truncated=jnp.zeros((5, 4), bool),
    )

    advantages, mask = group_relative_advantage_estimator(
        Trajectory(timesteps=timesteps, actions=None, aux=None), gamma, group_size=2
    )

    expected_mask = np.asarray(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        np.float32,
    )
    np.testing.assert_array_equal(mask, expected_mask)
    expected_returns = np.array([2.0, 3.0, 3.5, 3.5], np.float32)
    groups = expected_returns.reshape(2, 2)
    expected = (
        (groups - groups.mean(axis=1, keepdims=True))
        / (groups.std(axis=1, keepdims=True) + 1e-8)
    ).reshape(1, 4)
    np.testing.assert_allclose(
        advantages, np.broadcast_to(expected, (4, 4)), rtol=1e-5, atol=1e-6
    )


def test_q_lambda_follows_the_recursion():
    generator = np.random.default_rng(1)
    num_steps, num_envs, num_actions = 6, 3, 4
    gamma, lam = 0.9, 0.75
    reward = generator.normal(size=(num_steps, num_envs))
    aux_q = generator.normal(size=(num_steps, num_envs, num_actions))
    bootstrap_q = generator.normal(size=(num_envs, num_actions))
    terminated = generator.random((num_steps, num_envs)) < 0.2
    truncated = (generator.random((num_steps, num_envs)) < 0.2) & ~terminated
    timesteps = Timestep(
        obs=jnp.zeros((num_steps + 1, num_envs)),
        reward=pad(jnp.asarray(reward, jnp.float32)),
        terminated=pad(jnp.asarray(terminated)),
        truncated=pad(jnp.asarray(truncated)),
    )
    trajectory = Trajectory(
        timesteps=timesteps,
        actions=None,
        aux={"q_values": jnp.asarray(aux_q, jnp.float32)},
    )

    targets = q_lambda(trajectory, jnp.asarray(bootstrap_q, jnp.float32), gamma, lam)

    expected = np.zeros((num_steps, num_envs), np.float32)
    next_q = np.max(bootstrap_q, axis=-1)
    lambda_return = next_q.copy()
    for step in reversed(range(num_steps)):
        alive = 1.0 - terminated[step]
        td_target = reward[step] + gamma * alive * next_q
        lambda_return = td_target + gamma * lam * alive * (lambda_return - next_q)
        q_value = np.max(aux_q[step], axis=-1)
        lambda_return = np.where(truncated[step], q_value, lambda_return)
        expected[step] = lambda_return
        next_q = q_value
    np.testing.assert_allclose(targets, expected, rtol=1e-5, atol=1e-6)


def test_soft_td_lambda_follows_the_recursion():
    generator = np.random.default_rng(2)
    num_steps, num_envs = 6, 3
    gamma, td_lambda = 0.95, 0.8
    soft_reward = generator.normal(size=(num_steps, num_envs))
    value = generator.normal(size=(num_steps, num_envs))
    terminated = generator.random((num_steps, num_envs)) < 0.2
    truncated = (generator.random((num_steps, num_envs)) < 0.2) & ~terminated
    timesteps = Timestep(
        obs=jnp.zeros((num_steps + 1, num_envs)),
        reward=jnp.zeros((num_steps + 1, num_envs)),
        terminated=pad(jnp.asarray(terminated)),
        truncated=pad(jnp.asarray(truncated)),
    )
    trajectory = Trajectory(
        timesteps=timesteps,
        actions=None,
        aux={
            "soft_reward": jnp.asarray(soft_reward, jnp.float32),
            "value": jnp.asarray(value, jnp.float32),
        },
    )

    targets = soft_td_lambda(trajectory, gamma, td_lambda)

    expected = np.zeros((num_steps, num_envs), np.float32)
    lambda_return = value[-1].copy()
    cut = np.zeros(num_envs, bool)
    for step in reversed(range(num_steps)):
        bootstrap = np.where(
            cut,
            value[step],
            td_lambda * lambda_return + (1.0 - td_lambda) * value[step],
        )
        lambda_return = soft_reward[step] + gamma * (1.0 - terminated[step]) * bootstrap
        expected[step] = lambda_return
        cut = truncated[step]
    np.testing.assert_allclose(targets, expected, rtol=1e-5, atol=1e-6)
