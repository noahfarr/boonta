import collections
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import hydra
import jax
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.algorithms.wrappers import Wrapper as AlgorithmWrapper
from boonta.environments.wrappers import Wrapper as EnvironmentWrapper
from boonta.podracers.podracer import Lap, Pit
from hangar import recipes


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="benchmark",
)
def main(cfg):
    directory = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(
        OmegaConf.to_container(cfg, resolve=True), directory / "resolved.yaml"
    )
    if cfg.profile:
        flags = os.environ.get("XLA_FLAGS", "")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from hangar.benchmark import profile; profile(sys.argv[1])",
                str(directory),
            ],
            env=os.environ
            | {
                "XLA_FLAGS": f"{flags} --xla_gpu_enable_command_buffer= "
                f"--xla_dump_to={directory / 'hlo'} --xla_dump_hlo_as_text".strip()
            },
            check=True,
        )

    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))
    init_key, train_key, evaluate_key = jax.random.split(jax.random.key(cfg.seed), 3)
    num_steps = evaluation_steps(podracer)

    start = time.monotonic()
    state = jax.block_until_ready(podracer.init(init_key))
    results = {
        "batch_size": podracer.batch_size,
        "evaluation_steps": num_steps,
        "init_seconds": time.monotonic() - start,
    }
    state, results["training"] = measure(
        lambda state, key: podracer.train(state, key, podracer.batch_size),
        state,
        train_key,
        podracer.batch_size,
        cfg.repeats,
    )
    state, results["evaluation"] = measure(
        lambda state, key: (state, podracer.evaluate(state, key, num_steps)[1]),
        state,
        evaluate_key,
        num_steps,
        cfg.repeats,
    )
    podracer.close(state)
    jax.set_mesh(None)

    if (directory / "profile.json").exists():
        for name, profiled in json.loads(
            (directory / "profile.json").read_text()
        ).items():
            results[name] |= profiled
    (directory / "benchmark.json").write_text(json.dumps(results, indent=2))
    report(cfg, results)


def evaluation_steps(podracer):
    environment = podracer.environment
    steps_per_round = environment.num_envs * environment.num_agents
    return max(podracer.batch_size // steps_per_round, 1) * steps_per_round


def measure(call, state, key, num_steps, repeats):
    first, *keys = jax.random.split(key, repeats + 2)
    start = time.monotonic()
    state, _ = jax.block_until_ready(call(state, first))
    first_seconds = time.monotonic() - start
    durations = []
    for index, key in enumerate(keys):
        start = time.monotonic()
        state, _ = jax.block_until_ready(call(state, key))
        if index:
            durations.append(time.monotonic() - start)
    steps_per_second = num_steps / np.asarray(durations)
    return state, {
        "first_call_seconds": first_seconds,
        "milliseconds": float(np.median(durations) * 1e3),
        "steps_per_second": float(np.median(steps_per_second)),
        "steps_per_second_min": float(steps_per_second.min()),
        "steps_per_second_max": float(steps_per_second.max()),
    }


def report(cfg, results):
    choices = HydraConfig.get().runtime.choices
    print(f"\nboonta benchmark: {choices.algorithm} on {choices.environment}")
    print(f"\n  init {results['init_seconds']:31.1f} s")
    for name, steps in [
        ("training", f"{results['batch_size']:,} steps per update"),
        ("evaluation", f"{results['evaluation_steps']:,} steps per call"),
    ]:
        result = results[name]
        print(f"\n{name.capitalize()}, {steps}, median of {cfg.repeats} calls")
        print(f"  first call, compiling  {result['first_call_seconds']:12.1f} s")
        print(
            f"  steps per second       {result['steps_per_second']:12,.0f}"
            f"   ({result['steps_per_second_min']:,.0f} to "
            f"{result['steps_per_second_max']:,.0f})"
        )
        print(f"  per call               {result['milliseconds']:12.1f} ms")
        if "components" in result:
            print("  profile, one call with CUDA graphs off")
            for component, share in result["components"].items():
                print(f"    {component:28s}{share:7.1%}")
            print(f"    device busy {result['device_busy']:23.0%} of the call")
            print("  top kernels")
            for kernel, share in result["kernels"].items():
                print(f"    {share:6.1%}  {kernel[:80]}")
    if "components" not in results["training"]:
        print("\nNo profile: it needs a GPU.")
    else:
        print(f"\nTraces: {Path(results['training']['trace']).parent}")


SCOPE = re.compile(r"benchmark/([^/)]+)")


def track(name, function):
    def tracked(*args, **kwargs):
        with jax.named_scope(f"benchmark/{name}"):
            return function(*args, **kwargs)

    return tracked


class TrackedAlgorithm(AlgorithmWrapper):
    def step(self, state, carry, key, timestep, temperature=1.0):
        return track("algorithm.step", self.algorithm.step)(
            state, carry, key, timestep, temperature
        )

    def update(self, state, key, trajectory):
        return track("algorithm.update", self.algorithm.update)(state, key, trajectory)


class TrackedEnvironment(EnvironmentWrapper):
    def step(self, key, state, action):
        return track("environment.step", self._env.step)(key, state, action)

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def action_mask(self, state):
        return self._env.action_mask(state)

    def observe(self, state):
        return self._env.observe(state)

    def close(self, state):
        return self._env.close(state)


class TrackedPit(Pit):
    def __init__(self, pit):
        self.pit = pit

    def init(self, key, state):
        return self.pit.init(key, state)

    def update(self, state, key, trajectory, algorithm_state):
        return track("pit.update", self.pit.update)(
            state, key, trajectory, algorithm_state
        )

    def __call__(self, key, state):
        return track("pit", self.pit)(key, state)


class TrackedLap(Lap):
    def __init__(self, lap):
        self.lap = lap

    def init(self, key, state):
        return self.lap.init(key, state)

    def __call__(self, key, state):
        return track("lap", self.lap)(key, state)


def profile(directory):
    directory = Path(directory)
    if jax.default_backend() != "gpu":
        return
    cfg = OmegaConf.load(directory / "resolved.yaml")
    components = instantiate(cfg.recipe)
    components["algorithm"] = TrackedAlgorithm(components["algorithm"])
    if components.get("environment") is not None:
        components["environment"] = TrackedEnvironment(components["environment"])
    components["pit"] = TrackedPit(components.get("pit") or Pit())
    components["lap"] = TrackedLap(components.get("lap") or Lap())
    podracer = instantiate(cfg.podracer)(**components)
    jax.set_mesh(instantiate(cfg.mesh))
    num_steps = evaluation_steps(podracer)
    key = jax.random.key(cfg.seed)
    calls = {
        "training": lambda state, key: podracer.train(state, key, podracer.batch_size),
        "evaluation": lambda state, key: (
            state,
            podracer.evaluate(state, key, num_steps)[1],
        ),
    }

    state = podracer.init(key)
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    walls = {}
    for name, call in calls.items():
        for index in range(2):
            state, _ = jax.block_until_ready(
                call(state, jax.random.fold_in(key, index))
            )
        with jax.profiler.trace(
            str(directory / "trace" / name), profiler_options=options
        ):
            start = time.monotonic()
            state, _ = jax.block_until_ready(call(state, jax.random.fold_in(key, 2)))
            walls[name] = time.monotonic() - start
    podracer.close(state)

    scopes = _scopes(directory / "hlo")
    shutil.rmtree(directory / "hlo")
    (directory / "profile.json").write_text(
        json.dumps(
            {
                name: _profile(directory / "trace" / name, scopes, wall)
                for name, wall in walls.items()
            },
            indent=2,
        )
    )


def _profile(traced, scopes, wall):
    (path, *_) = sorted(traced.rglob("*.trace.json.gz"))
    with gzip.open(path) as file:
        events = json.load(file)["traceEvents"]
    devices = {
        event["pid"]
        for event in events
        if event.get("ph") == "M"
        and event.get("name") == "process_name"
        and str(event.get("args", {}).get("name", "")).startswith("/device:")
    }
    components, kernels = collections.Counter(), collections.Counter()
    for event in events:
        details = event.get("args", {})
        if (
            event.get("ph") == "X"
            and event.get("pid") in devices
            and "kernel_details" in details
        ):
            scope = scopes.get((details.get("hlo_module"), details.get("hlo_op")))
            components[scope or "other"] += event["dur"]
            kernels[f"{event['name']} ({scope or 'other'})"] += event["dur"]
    total = sum(components.values())
    return {
        "components": {
            name: duration / total for name, duration in components.most_common()
        },
        "device_busy": total / 1e6 / len(devices) / wall,
        "kernels": {
            name: duration / total for name, duration in kernels.most_common(10)
        },
        "trace": str(traced),
    }


def _scopes(dump):
    scopes = {}
    for path in sorted(dump.glob("*after_optimizations.txt")):
        _, module, *_ = path.name.split(".")
        computations, current = {}, None
        for line in path.read_text().splitlines():
            if line and not line[0].isspace() and line.endswith("{"):
                current = re.match(r"(?:ENTRY )?%?([\w.\-]+)", line).group(1)
                computations[current] = []
            elif current and " = " in line and line.startswith("  "):
                name = re.match(r"\s+(?:ROOT )?%?([\w.\-]+) = ", line).group(1)
                op_name = re.search(r'op_name="([^"]*)"', line)
                found = SCOPE.findall(op_name.group(1)) if op_name else []
                calls = re.findall(
                    r"(?:calls|to_apply|body|condition)=%([\w.\-]+)", line
                )
                computations[current].append(
                    (name, found[-1] if found else None, calls)
                )

        for computation in computations.values():
            for name, scope, calls in computation:
                if scope is None:
                    tally = sum(
                        (_votes(computations, call, {call}) for call in calls),
                        collections.Counter(),
                    )
                    scope = max(tally, key=tally.get) if tally else None
                scopes[module, name] = scope
    return scopes


def _votes(computations, computation, seen):
    tally = collections.Counter()
    for _, scope, calls in computations.get(computation, []):
        if scope is not None:
            tally[scope] += 1
        for call in set(calls) - seen:
            tally += _votes(computations, call, seen | {call})
    return tally


if __name__ == "__main__":
    main()
