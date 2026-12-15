import performax as px

px.enable_device_profiling()
px.enable_barriers()

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from boonta import Trajectory
from boonta.algorithms.wrappers import Wrapper as AlgorithmWrapper
from boonta.environments.wrappers import Wrapper as EnvironmentWrapper
from boonta.podracers.podracer import Lap, Pit


def compose(overrides):
    with hydra.initialize(version_base=None, config_path="../config"):
        cfg = hydra.compose(
            config_name="train", overrides=list(overrides), return_hydra_config=True
        )
    HydraConfig.instance().set_config(cfg)
    return cfg


def sample(key, shape, space):
    if jnp.issubdtype(space.dtype, jnp.integer):
        return jax.random.randint(
            key, shape, space.low, jnp.asarray(space.high) + 1, space.dtype
        )
    return jax.random.uniform(key, shape, space.dtype, space.low, space.high)


@dataclass
class TrackedAlgorithm(AlgorithmWrapper):
    def step(self, state, carry, key, timestep, temperature=1.0):
        return px.track(name="algorithm/step")(self.algorithm.step)(
            state, carry, key, timestep, temperature
        )

    def update(self, state, key, trajectory):
        return px.track(name="algorithm/update")(self.algorithm.update)(
            state, key, trajectory
        )


class TrackedEnvironment(EnvironmentWrapper):
    def step(self, key, state, action):
        return px.track(name="environment/step")(self._env.step)(key, state, action)

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def action_mask(self, state):
        return self._env.action_mask(state)

    def observe(self, state):
        return self._env.observe(state)

    def render(self, state):
        return self._env.render(state)

    def close(self, state):
        return self._env.close(state)


class TrackedPit(Pit):
    def __init__(self, pit):
        self.pit = pit

    def init(self, key, state):
        return self.pit.init(key, state)

    def update(self, state, key, trajectory, algorithm_state):
        return px.track(name="pit/update")(self.pit.update)(
            state, key, trajectory, algorithm_state
        )

    def __call__(self, key, state):
        return px.track(name="pit")(self.pit)(key, state)


class TrackedLap(Lap):
    def __init__(self, lap):
        self.lap = lap

    def init(self, key, state):
        return self.lap.init(key, state)

    def __call__(self, key, state):
        return px.track(name="lap")(self.lap)(key, state)


def benchmark(overrides, num_steps, seed):
    cfg = compose(overrides)
    components = instantiate(cfg.recipe)
    components["algorithm"] = TrackedAlgorithm(components["algorithm"])
    if components.get("environment") is not None:
        components["environment"] = TrackedEnvironment(components["environment"])
    components["pit"] = TrackedPit(components.get("pit") or Pit())
    components["lap"] = TrackedLap(components.get("lap") or Lap())
    podracer = instantiate(cfg.podracer)(**components)
    algorithm, environment = podracer.algorithm, podracer.environment

    num_envs = podracer.environment.num_envs
    rollout_length = podracer.rollout_length
    num_agents = getattr(environment, "num_agents", 1)
    batch_size = num_envs * rollout_length * num_agents
    if num_steps is None:
        num_steps = 4 * podracer.batch_size
    num_steps -= num_steps % podracer.batch_size
    space = environment.action_space()

    env_key, collect_key, update_key, init_key, train_key = jax.random.split(
        jax.random.key(seed), 5
    )

    action_shape = (
        (num_envs, num_agents, *space.shape)
        if num_agents > 1
        else (num_envs, *space.shape)
    )

    @jax.jit
    def rollout(environment_state, timestep, key):
        def step(carry, key):
            environment_state, timestep = carry
            action_key, step_key = jax.random.split(key)
            action = sample(action_key, action_shape, space)
            return environment.step(step_key, environment_state, action), None

        keys = jax.random.split(key, num_steps)
        carry, _ = jax.lax.scan(step, (environment_state, timestep), keys)
        return carry

    @jax.jit
    def collect(algorithm_state, carry, environment_state, timestep, key):
        initial_carry = carry

        def step(loop, key):
            algorithm_state, carry, environment_state, timestep = loop
            algorithm_key, environment_key = jax.random.split(key)
            next_state, next_carry, action, aux = algorithm.step(
                algorithm_state, carry, algorithm_key, timestep, 1.0
            )
            environment_state, next_timestep = environment.step(
                environment_key, environment_state, action
            )
            return (
                next_state,
                next_carry,
                environment_state,
                next_timestep,
            ), (timestep, action, aux)

        keys = jax.random.split(key, num_steps)
        loop, (timesteps, actions, aux) = jax.lax.scan(
            step, (algorithm_state, carry, environment_state, timestep), keys
        )
        _, final_carry, _, final_timestep = loop
        trajectory = Trajectory(
            timesteps=jax.tree.map(
                lambda steps, last: jnp.concatenate([steps, last[None]]),
                timesteps,
                final_timestep,
            ),
            actions=actions,
            aux=aux,
            initial_carry=initial_carry,
            carry=final_carry,
        )
        return loop, trajectory

    update = jax.jit(algorithm.update)

    environment_state, timestep = environment.init(env_key)
    jax.block_until_ready(rollout(environment_state, timestep, env_key))

    start = time.monotonic()
    jax.block_until_ready(rollout(environment_state, timestep, env_key))
    env_time = time.monotonic() - start

    algorithm_state, carry = algorithm.init(init_key, timestep)
    loop, _ = collect(algorithm_state, carry, environment_state, timestep, collect_key)
    loop, trajectory = jax.block_until_ready(collect(*loop, collect_key))

    start = time.monotonic()
    loop, trajectory = jax.block_until_ready(collect(*loop, collect_key))
    rollout_time = time.monotonic() - start

    algorithm_state, *_ = loop
    algorithm_state = update(algorithm_state, update_key, trajectory)
    jax.block_until_ready(update(algorithm_state, update_key, trajectory))

    start = time.monotonic()
    jax.block_until_ready(update(algorithm_state, update_key, trajectory))
    update_time = time.monotonic() - start
    environment.close(environment_state)

    def train(state):
        state = podracer.train(state, train_key, num_steps)
        if isinstance(state, tuple):
            state, _ = state
        return state

    state = jax.block_until_ready(train(train(podracer.init(init_key))))

    clock = []

    def race(state):
        start = time.monotonic()
        state = jax.block_until_ready(train(state))
        clock.append(time.monotonic() - start)
        return state

    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    with tempfile.TemporaryDirectory() as directory:
        with jax.profiler.trace(directory, profiler_options=options):
            state = race(state)
        stats = px.Profile(
            host=px.ProfileResult.from_events(px.parse_perfetto_trace(Path(directory))),
            device=px.ProfileResult.from_events(px.parse_device_trace(Path(directory))),
        )
    (train_time,) = clock
    podracer.close(state)

    return {
        "num_envs": num_envs,
        "batch_size": batch_size,
        "environment/SPS": batch_size / env_time,
        "rollout/SPS": batch_size / rollout_time,
        "update/SPS": batch_size / update_time,
        "training/SPS": num_steps / train_time,
    }, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    results, stats = benchmark(args.overrides, args.num_steps, args.seed)
    for name, value in results.items():
        print(f"{name}: {value:,.0f}")
    print(stats.device)
