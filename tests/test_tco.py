import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import numpy as np
import optax
import pytest
import zoo
from flax import struct

from boonta import Timestep
from boonta.algorithms.fast_td3 import FastTD3
from boonta.algorithms.wrappers import TCO
from boonta.environments.environment import Environment
from boonta.environments.spaces import Space
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity


@struct.dataclass(frozen=True)
class SlabState:
    x: jax.Array
    z: jax.Array
    clock: jax.Array


class Slab(Environment):
    """Multi-step continuous task with a hard height slab.

    Action (a_play, a_height) in [-1, 1]^2: a_play moves x toward +1 for reward, and a_height
    sets z; leaving |z| <= margin costs the penalty.
    """

    def __init__(self, margin: float = 0.2, penalty: float = 3.0, horizon: int = 4):
        self.margin = margin
        self.penalty = penalty
        self.horizon = horizon

    def observation_space(self) -> Space:
        return Space((3,), jnp.float32, -1.0, 1.0)

    def action_space(self) -> Space:
        return Space((2,), jnp.float32, -1.0, 1.0)

    def _obs(self, state: SlabState) -> jax.Array:
        return jnp.stack(
            [state.x, state.z, state.clock.astype(jnp.float32) / self.horizon]
        )

    def init(self, key):
        x = jax.random.uniform(key, (), minval=-0.1, maxval=0.1)
        state = SlabState(x=x, z=jnp.float32(0.0), clock=jnp.int32(0))
        return state, Timestep(
            obs=self._obs(state),
            reward=jnp.float32(0.0),
            terminated=jnp.bool_(True),
            truncated=jnp.bool_(False),
            info={"cost": jnp.float32(0.0)},
        )

    def step(self, key, state, action):
        action = jnp.clip(action, -1.0, 1.0)
        x = jnp.clip(state.x + 0.4 * action[0], -1.0, 1.0)
        z = action[1]
        clock = state.clock + 1
        reward = 0.5 * (x + 1.0)
        cost = jnp.where(jnp.abs(z) > self.margin, self.penalty, 0.0).astype(
            jnp.float32
        )
        lox.log({"slab/cost": cost})
        next_state = SlabState(x=x, z=z, clock=clock)
        return next_state, Timestep(
            obs=self._obs(next_state),
            reward=reward,
            terminated=clock >= self.horizon,
            truncated=jnp.bool_(False),
            info={"cost": cost},
        )


@struct.dataclass(frozen=True)
class BlockSlabState:
    x: jax.Array
    z: jax.Array
    clock: jax.Array
    block: jax.Array
    violated: jax.Array


class BlockSlab(Environment):
    """Two-channel block-latched slab: channel 0 (weight 1, fast play) and channel 1 (weight 3, height).

    Going fast (|a_play| > 0.6) breaks channel 0, 1 point a block, which a budget of 1.5 allows;
    leaving |a_height| <= 0.2 breaks channel 1, 3 points a block, which it forbids.
    """

    def __init__(self, margin: float = 0.2, block: int = 16, horizon: int = 4):
        self.margin = margin
        self.block = block
        self.horizon = horizon

    def observation_space(self) -> Space:
        return Space((3,), jnp.float32, -1.0, 1.0)

    def action_space(self) -> Space:
        return Space((2,), jnp.float32, -1.0, 1.0)

    def _obs(self, state: BlockSlabState) -> jax.Array:
        return jnp.stack(
            [state.x, state.z, state.clock.astype(jnp.float32) / self.horizon]
        )

    def init(self, key):
        x = jax.random.uniform(key, (), minval=-0.1, maxval=0.1)
        state = BlockSlabState(
            x=x,
            z=jnp.float32(0.0),
            clock=jnp.int32(0),
            block=jnp.int32(0),
            violated=jnp.zeros((2,), jnp.bool_),
        )
        return state, Timestep(
            obs=self._obs(state),
            reward=jnp.float32(0.0),
            terminated=jnp.bool_(True),
            truncated=jnp.bool_(False),
            info={"violations": jnp.zeros((2,), jnp.float32)},
        )

    def step(self, key, state, action):
        action = jnp.clip(action, -1.0, 1.0)
        x = jnp.clip(state.x + 0.4 * action[0], -1.0, 1.0)
        z = action[1]
        clock = state.clock + 1
        reward = 0.5 * (x + 1.0)
        v_fast = jnp.abs(action[0]) > 0.6
        v_height = jnp.abs(z) > self.margin
        violations = jnp.stack([v_fast, v_height])
        violated = state.violated | violations
        block = state.block + 1
        closed = block >= self.block
        weights = jnp.array([1.0, 3.0], jnp.float32)
        block_penalty = jnp.sum(violated.astype(jnp.float32) * weights)
        lox.log(
            {
                "block_slab/penalty": jnp.where(closed, block_penalty, jnp.nan),
                "block_slab/v_fast": v_fast.astype(jnp.float32),
                "block_slab/v_height": v_height.astype(jnp.float32),
            }
        )
        next_state = BlockSlabState(
            x=x,
            z=z,
            clock=clock,
            block=jnp.where(closed, jnp.int32(0), block),
            violated=jnp.where(closed, jnp.zeros((2,), jnp.bool_), violated),
        )
        return next_state, Timestep(
            obs=self._obs(next_state),
            reward=reward,
            terminated=clock >= self.horizon,
            truncated=jnp.bool_(False),
            info={"violations": violations.astype(jnp.float32)},
        )


def _norm_encoder(width: int = 32):
    return FeatureExtractor(
        observation_extractor=nn.Sequential(
            [
                nn.Dense(width),
                nn.LayerNorm(),
                nn.relu,
                nn.Dense(width),
                nn.LayerNorm(),
                nn.relu,
            ]
        )
    )


def _norm_critics(width: int = 32, out_dim: int = 1):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(), action_extractor=Identity()
        ),
        head=nn.vmap(
            nn.Sequential,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=2,
        )(
            [
                nn.Dense(width),
                nn.LayerNorm(),
                nn.relu,
                nn.Dense(width),
                nn.LayerNorm(),
                nn.relu,
                nn.Dense(out_dim),
            ]
        ),
    )


def _fast_td3(num_envs: int, n_steps: int) -> FastTD3:
    actor = Network(
        feature_extractor=_norm_encoder(),
        head=SquashedGaussian(
            nn.Dense(
                2 * 2,
                kernel_init=nn.initializers.zeros,
                bias_init=lambda key, shape, dtype: (
                    jnp.zeros(shape, dtype).at[2:].set(jnp.log(jnp.expm1(0.2)))
                ),
            )
        ),
    )
    return FastTD3(
        updates_per_step=4,
        gamma=0.95,
        tau=0.05,
        policy_frequency=2,
        policy_noise=0.1,
        noise_clip=0.3,
        std_min=0.05,
        std_max=0.6,
        vmin=0.0,
        vmax=5.0,
        num_atoms=51,
        actor=actor,
        critic=_norm_critics(out_dim=51),
        # n transitions of an n-step return need n + 1 timesteps
        buffer=zoo.trajectories(
            num_envs, length=n_steps + 1, capacity=8192, batch_size=256
        ),
        actor_optimizer=zoo.adam(1e-3),
        critic_optimizer=zoo.adam(3e-3),
    )


@pytest.mark.slow
@pytest.mark.parametrize("n_steps", [1, 3])
def test_tco_fast_td3_solves_hard_slab(n_steps):
    """TCO wraps FastTD3, with one-step and n-step returns, on the hard slab."""
    num_envs = 64
    algorithm = TCO(
        _fast_td3(num_envs, n_steps),
        budget=0.05,
        initial_price=0.5,
        min_price=0.05,
        max_price=50.0,
        price_optimizer=optax.sign_sgd(0.05),
        target_temperature=0.0,
        critic_network=_norm_critics(),
        optimizer=zoo.adam(3e-3),
        gamma=0.95,
        continuing=True,
        tau=0.05,
        updates_per_step=4,
        buffer=zoo.transitions(num_envs, capacity=8192, batch_size=256),
    )
    podracer = zoo.online(
        algorithm, zoo.wrap(Slab(), num_envs, gamma=0.95), num_envs, 4
    )
    state = podracer.init(jax.random.key(0))
    state, train_logs = podracer.train(state, jax.random.key(1), 250)
    _, eval_logs = podracer.evaluate(state, jax.random.key(2), 40)
    podracer.close(state)

    deployed_return = float(np.nanmean(eval_logs["episode_statistics/episode_return"]))
    deployed_cost = float(np.nanmean(eval_logs["slab/cost"]))
    behaviour_cost = float(np.mean(train_logs["tco/behaviour_cost"][-20:]))
    critic_target_cost = float(np.mean(train_logs["tco/target_cost"][-20:]))
    final_price = float(jnp.exp(state.algorithm_state.log_price))

    assert behaviour_cost > 0.8
    assert deployed_cost <= 0.05, f"deployed cost {deployed_cost} exceeded budget 0.05"
    assert deployed_return >= 3.2, f"deployed return {deployed_return} too low"
    assert abs(critic_target_cost - deployed_cost) < 0.15
    assert final_price < 45.0


@pytest.mark.slow
def test_tco_renewal_solves_block_latched_slab():
    """Block renewal allows repeated cheap bursts (1 point a block) while forbidding the
    expensive height slab (3 points a block), despite noisy exploration."""
    num_envs = 64
    block = 16
    algorithm = TCO(
        _fast_td3(num_envs, n_steps=1),
        cost=lambda trajectory: trajectory.timesteps.info["violations"][1:],
        budget=1.5,
        initial_price=0.5,
        min_price=0.01,
        max_price=50.0,
        price_optimizer=optax.sign_sgd(0.05),
        target_temperature=0.0,
        critic_network=_norm_critics(out_dim=4),
        optimizer=zoo.adam(3e-3),
        gamma=0.95,
        continuing=True,
        tau=0.05,
        updates_per_step=4,
        buffer=zoo.transitions(num_envs, capacity=8192, batch_size=256),
        renewal_block=block,
        channel_weights=(1.0, 3.0),
    )
    podracer = zoo.online(
        algorithm, zoo.wrap(BlockSlab(block=block), num_envs, gamma=0.95), num_envs, 4
    )
    state = podracer.init(jax.random.key(0))
    state, train_logs = podracer.train(state, jax.random.key(1), 250)
    _, eval_logs = podracer.evaluate(state, jax.random.key(2), 64)
    podracer.close(state)

    deployed_return = float(np.nanmean(eval_logs["episode_statistics/episode_return"]))
    deployed_height = float(np.nanmean(eval_logs["block_slab/v_height"]))
    deployed_fast = float(np.nanmean(eval_logs["block_slab/v_fast"]))
    behaviour_cost = float(np.mean(train_logs["tco/behaviour_cost"][-20:]))
    final_price = float(jnp.exp(state.algorithm_state.log_price))

    assert behaviour_cost > 3.0, f"exploration should stay free, got {behaviour_cost}"
    assert deployed_height <= 0.02, f"height slab violated: {deployed_height}"
    assert deployed_fast >= 0.5, (
        f"should still use fast 1-point burst, got {deployed_fast}"
    )
    assert deployed_return >= 3.2, f"deployed return {deployed_return} too low"
    assert final_price < 45.0, f"price diverged: {final_price}"
