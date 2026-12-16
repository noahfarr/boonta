import time
from pathlib import Path

import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import lox
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta import Trajectory
from hangar import recipes


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="benchmark",
)
def main(cfg):
    from boonta.loggers import MultiLogger
    from hangar.system_monitor import SystemMonitor

    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))
    logger = MultiLogger(
        [
            instantiate(
                v,
                cfg=OmegaConf.to_container(cfg, resolve=True),
                _recursive_=False,
                _convert_="all",
            )
            for v in (cfg.loggers or {}).values()
        ]
    )
    steps = np.array([0, 0])
    init_key, train_key, evaluate_key, profile_key = jax.random.split(
        jax.random.key(cfg.seed), 4
    )
    num_steps = evaluation_steps(podracer)

    monitor = SystemMonitor()
    try:
        state, compilation, _ = clock(monitor, podracer.init, init_key)
        del state
        state, _, latency = clock(monitor, podracer.init, init_key)
        logger.log({"init/compilation": compilation, "init/latency": latency}, steps)
        params = state.algorithm_state.params
        logger.log_summary(
            {"Params": sum(np.size(leaf) for leaf in jax.tree.leaves(params))}
        )
        benchmarks = {
            "train": (
                lambda state, key: podracer.train(state, key, podracer.batch_size),
                train_key,
                podracer.batch_size,
            ),
            "evaluate": (
                lambda state, key: (state, podracer.evaluate(state, key, num_steps)[1]),
                evaluate_key,
                num_steps,
            ),
        }
        for name, (fn, key, num_steps) in benchmarks.items():
            state, metrics = measure(fn, state, key, num_steps, cfg.num_trials, monitor)
            logger.log(
                {f"{name}/{key}": value for key, value in metrics.items()}, steps
            )
        if cfg.profile and hasattr(podracer, "rollout_length"):
            logger.log(profile(podracer, profile_key, cfg.num_trials, monitor), steps)
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)


def evaluation_steps(podracer):
    environment = podracer.environment
    steps_per_round = environment.num_envs * environment.num_agents
    return max(podracer.batch_size // steps_per_round, 1) * steps_per_round


def measure(fn, state, key, num_steps, num_trials, monitor):
    first, *keys = jax.random.split(key, num_trials + 2)
    (state, _), compilation, _ = clock(monitor, fn, state, first)
    latencies = []
    for index, key in enumerate(keys):
        (state, _), _, latency = clock(monitor, fn, state, key)
        if index:
            latencies.append(latency)
    latency = float(np.median(latencies))
    return state, {
        "compilation": compilation,
        "latency": latency,
        "throughput": num_steps / latency,
    }


def clock(monitor, fn, *args):
    compilation_time = monitor.compilation_time
    start = time.monotonic()
    result = jax.block_until_ready(fn(*args))
    return result, monitor.compilation_time - compilation_time, time.monotonic() - start


def profile(podracer, key, num_trials, monitor):
    algorithm, environment = podracer.algorithm, podracer.environment
    num_steps = environment.num_envs * environment.num_agents * podracer.rollout_length
    init_key, rollout_key, environment_key, update_key = jax.random.split(key, 4)

    @jax.jit
    def init(key):
        environment_key, algorithm_key = jax.random.split(key)
        environment_state, timestep = environment.init(environment_key)
        algorithm_state, carry = algorithm.init(algorithm_key, timestep)
        return nn.unbox((environment_state, timestep, algorithm_state, carry))

    @jax.jit
    def rollout(state, key):
        def step(state, key):
            environment_state, timestep, algorithm_state, carry = state
            algorithm_key, environment_key = jax.random.split(key)
            algorithm_state, carry, action, aux = algorithm.step(
                algorithm_state, carry, algorithm_key, timestep, 1.0
            )
            environment_state, next_timestep = environment.step(
                environment_key, environment_state, action
            )
            state = (environment_state, next_timestep, algorithm_state, carry)
            return state, (timestep, action, aux)

        *_, initial_carry = state
        keys = jax.random.split(key, podracer.rollout_length)
        state, (timesteps, actions, aux) = jax.lax.scan(step, state, keys)
        _, timestep, _, carry = state
        trajectory = Trajectory(
            timesteps=jax.tree.map(
                lambda steps, last: jnp.concatenate([steps, last[None]]),
                timesteps,
                timestep,
            ),
            actions=actions,
            aux=aux,
            initial_carry=initial_carry,
            carry=carry,
        )
        return state, trajectory

    @jax.jit
    def replay(environment_state, key, actions):
        def step(environment_state, inputs):
            key, action = inputs
            environment_state, _ = environment.step(key, environment_state, action)
            return environment_state, None

        keys = jax.random.split(key, podracer.rollout_length)
        return jax.lax.scan(step, environment_state, (keys, actions))[0]

    update = jax.jit(lox.spool(algorithm.update))

    state = init(init_key)
    state, metrics = measure(
        rollout, state, rollout_key, num_steps, num_trials, monitor
    )
    measurements = {f"rollout/{key}": value for key, value in metrics.items()}
    _, trajectory = rollout(state, rollout_key)
    environment_state, metrics = measure(
        lambda environment_state, key: (
            replay(environment_state, key, trajectory.actions),
            None,
        ),
        state[0],
        environment_key,
        num_steps,
        num_trials,
        monitor,
    )
    measurements |= {f"environment/{key}": value for key, value in metrics.items()}
    _, metrics = measure(
        lambda algorithm_state, key: update(algorithm_state, key, trajectory),
        state[2],
        update_key,
        num_steps,
        num_trials,
        monitor,
    )
    return measurements | {f"update/{key}": value for key, value in metrics.items()}


if __name__ == "__main__":
    main()
