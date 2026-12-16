import collections
import dataclasses
import os
import re
import tempfile
import time
from pathlib import Path

import hydra
import jax
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.podracers.podracer import Pit
from hangar import recipes

HLO = tempfile.TemporaryDirectory()
os.environ["XLA_FLAGS"] = (
    f"{os.environ.get('XLA_FLAGS', '')} --xla_dump_to={HLO.name} --xla_dump_hlo_as_text"
)
jax.config.update("jax_enable_compilation_cache", False)


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="profile",
)
def main(cfg):
    directory = Path(HydraConfig.get().runtime.output_dir)

    from boonta.loggers import MultiLogger
    from hangar.system_monitor import SystemMonitor

    def wrap(components):
        components["algorithm"] = Tracked(
            track(components["algorithm"]), "algorithm", {"init", "step", "update"}
        )
        components["environment"] = Tracked(
            components["environment"], "environment", {"init", "step"}
        )
        if "dataset" in components:
            components["dataset"] = Tracked(
                components["dataset"], "dataset", {"sample"}
            )
        components["pit"] = Tracked(components.get("pit") or Pit(), "pit", {"update"})
        return components

    jax.set_mesh(None)
    podracer = recipes.make(cfg, wrap)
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
    init_key, train_key, evaluate_key = jax.random.split(jax.random.key(cfg.seed), 3)
    environment = podracer.environment
    num_instances = environment.num_envs * environment.num_agents
    num_steps = max(podracer.batch_size // num_instances, 1) * num_instances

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

        def train(state, key):
            return podracer.train(state, key, podracer.batch_size)

        def evaluate(state, key):
            _, logs = podracer.evaluate(state, key, num_steps)
            return state, logs

        benchmarks = {
            "train": (train, train_key, podracer.batch_size),
            "evaluate": (evaluate, evaluate_key, num_steps),
        }
        for name, (fn, key, num_steps) in benchmarks.items():
            state, metrics = benchmark(
                fn, state, key, num_steps, cfg.num_trials, monitor
            )
            state, seconds = profile(directory, fn, state, key)
            metrics |= seconds
            logger.log(
                {f"{name}/{key}": value for key, value in metrics.items()}, steps
            )
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)


def benchmark(fn, state, key, num_steps, num_trials, monitor):
    compilation_key, *trial_keys = jax.random.split(key, num_trials + 2)
    (state, _), compilation, _ = clock(monitor, fn, state, compilation_key)
    latencies = []
    for index, trial_key in enumerate(trial_keys):
        (state, _), _, latency = clock(monitor, fn, state, trial_key)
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


class Tracked:
    def __init__(self, component, name, methods):
        self.component, self.name, self.methods = component, name, methods

    def __getattr__(self, attribute):
        value = getattr(object.__getattribute__(self, "component"), attribute)
        if attribute not in self.methods:
            return value

        def tracked(*args, **kwargs):
            with jax.named_scope(f"{self.name}.{attribute}"):
                return value(*args, **kwargs)

        return tracked

    def __call__(self, *args, **kwargs):
        with jax.named_scope(self.name):
            return self.component(*args, **kwargs)


def profile(directory, fn, state, key):
    traced = directory / "trace" / fn.__name__
    with jax.profiler.trace(str(traced)):
        state, _ = jax.block_until_ready(fn(state, key))
    scopes = {}
    for dump in Path(HLO.name).glob("module_*after_optimizations.txt"):
        module, *_ = dump.name.split(".")
        program = int(module.removeprefix("module_"))
        for kernel, op_name in INSTRUCTION.findall(dump.read_text()):
            if scope := part(op_name):
                scopes[program, kernel] = scope
                scopes[program, re.sub(r"[.\-]", "_", kernel)] = scope
    (path,) = traced.rglob("*.xplane.pb")
    durations = collections.Counter()
    for plane in jax.profiler.ProfileData.from_file(str(path)).planes:
        if not plane.name.startswith("/device:"):
            continue
        for line in plane.lines:
            for event in line.events:
                stats = dict(event.stats)
                program = int(stats.get("program_id", -1))
                owner = "memcpy" if "memcpy" in event.name.lower() else "podracer"
                scope = scopes.get((program, stats.get("hlo_op")))
                scope = scope or scopes.get((program, event.name), owner)
                durations[scope] += event.duration_ns
    return state, {scope: duration / 1e9 for scope, duration in durations.items()}


INSTRUCTION = re.compile(r'^ +(?:ROOT )?%?([\w.\-]+) = [^\n]*op_name="([^"]*)"', re.M)
SCOPE = re.compile(
    r"((?:\w+\()*)((?:algorithm|environment|dataset|network|optimizer)\.\w+|pit"
    r"|advantage_estimator)\)*"
)
PARTS = {
    "network": {"init", "apply", "initialize_carry"},
    "optimizer": {"init", "update"},
    "advantage_estimator": set(),
}


def track(algorithm):
    if not dataclasses.is_dataclass(algorithm) or isinstance(algorithm, type):
        return algorithm
    changes = {
        field.name: Tracked(value, field.name, PARTS[field.name])
        if field.name in PARTS
        else track(value)
        for field in dataclasses.fields(algorithm)
        if field.init
        and (value := getattr(algorithm, field.name)) is not None
        and (field.name in PARTS or hasattr(value, "update") and hasattr(value, "step"))
    }
    return dataclasses.replace(algorithm, **changes) if changes else algorithm


def part(op_name):
    owner, field = None, None
    for token in op_name.split("/"):
        if match := SCOPE.fullmatch(token):
            transforms, name = match.groups()
            if name.startswith(("network.", "optimizer.", "advantage_estimator")):
                if name == "network.apply":
                    backward = "transpose(" in transforms or field == "network.backward"
                    name = "network.backward" if backward else "network.forward"
                field = name
            else:
                owner, field = name, None
    if owner is None:
        return None
    return f"{owner}/{field}" if field else owner


if __name__ == "__main__":
    main()
