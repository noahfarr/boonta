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
    if cfg.breakdown:
        flags = os.environ.get("XLA_FLAGS", "")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from hangar.benchmark import trace; trace(sys.argv[1])",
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
    init_key, *keys = jax.random.split(jax.random.key(cfg.seed), cfg.repeats + 3)

    def train(state, key):
        state, _ = jax.block_until_ready(
            podracer.train(state, key, podracer.batch_size)
        )
        return state

    start = time.monotonic()
    state = jax.block_until_ready(podracer.init(init_key))
    init_time = time.monotonic() - start
    start = time.monotonic()
    state = train(state, keys[0])
    first_train_time = time.monotonic() - start
    state = train(state, keys[1])

    durations = []
    for key in keys[2:]:
        start = time.monotonic()
        state = train(state, key)
        durations.append(time.monotonic() - start)
    podracer.close(state)
    jax.set_mesh(None)

    steps_per_second = podracer.batch_size / np.asarray(durations)
    results = {
        "batch_size": podracer.batch_size,
        "init_seconds": init_time,
        "first_train_seconds": first_train_time,
        "update_milliseconds": float(np.median(durations) * 1e3),
        "steps_per_second": float(np.median(steps_per_second)),
        "steps_per_second_min": float(steps_per_second.min()),
        "steps_per_second_max": float(steps_per_second.max()),
    }

    if (directory / "breakdown.json").exists():
        results |= json.loads((directory / "breakdown.json").read_text())
    (directory / "benchmark.json").write_text(json.dumps(results, indent=2))
    report(cfg, results)


def report(cfg, results):
    choices = HydraConfig.get().runtime.choices
    print(
        f"\nboonta benchmark: {choices.algorithm} on {choices.environment}, "
        f"{results['batch_size']:,} steps per update\n"
    )
    print("Compilation")
    print(f"  init                {results['init_seconds']:10.1f} s")
    print(f"  first train         {results['first_train_seconds']:10.1f} s\n")
    print(f"Throughput, median of {cfg.repeats} updates")
    print(
        f"  steps per second    {results['steps_per_second']:10,.0f}"
        f"   ({results['steps_per_second_min']:,.0f} to "
        f"{results['steps_per_second_max']:,.0f})"
    )
    print(f"  per update          {results['update_milliseconds']:10.1f} ms")
    if "components" not in results:
        print("\nNo breakdown: it needs a GPU.")
        return
    print("\nDevice time by component, one update with CUDA graphs off")
    for name, share in results["components"].items():
        print(f"  {name:28s}{share:7.1%}")
    print(f"  device busy {results['device_busy']:23.0%} of the update")
    print("\nTop kernels")
    for name, share in results["kernels"].items():
        print(f"  {share:6.1%}  {name[:80]}")
    print(f"\nTrace: {results['trace']}")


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


def trace(directory):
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
    keys = jax.random.split(jax.random.key(cfg.seed), 4)

    def train(state, key):
        state, _ = jax.block_until_ready(
            podracer.train(state, key, podracer.batch_size)
        )
        return state

    state = train(train(podracer.init(keys[0]), keys[1]), keys[2])
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    traced = directory / "trace"
    with jax.profiler.trace(str(traced), profiler_options=options):
        start = time.monotonic()
        state = train(state, keys[3])
        wall = time.monotonic() - start
    podracer.close(state)

    scopes = _scopes(directory / "hlo")
    shutil.rmtree(directory / "hlo")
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
    (directory / "breakdown.json").write_text(
        json.dumps(
            {
                "components": {
                    name: duration / total
                    for name, duration in components.most_common()
                },
                "device_busy": total / 1e6 / len(jax.devices()) / wall,
                "kernels": {
                    name: duration / total for name, duration in kernels.most_common(10)
                },
                "trace": str(traced),
            },
            indent=2,
        )
    )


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
