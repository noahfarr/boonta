import collections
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

from boonta.podracers.podracer import Lap, Pit
from hangar import recipes  # noqa: F401

HLO = tempfile.TemporaryDirectory(prefix="boonta-benchmark-")
os.environ["XLA_FLAGS"] = (
    f"{os.environ.get('XLA_FLAGS', '')} --xla_dump_to={HLO.name} --xla_dump_hlo_as_text"
)


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="benchmark",
)
def main(cfg):
    directory = Path(HydraConfig.get().runtime.output_dir)

    from boonta.loggers import MultiLogger
    from hangar.system_monitor import SystemMonitor

    jax.set_mesh(None)
    components = instantiate(cfg.recipe)
    components["algorithm"] = Tracked(
        components["algorithm"], "algorithm", {"step", "update"}
    )
    components["environment"] = Tracked(
        components["environment"], "environment", {"step"}
    )
    if "dataset" in components:
        components["dataset"] = Tracked(components["dataset"], "dataset", {"sample"})
    components["pit"] = Tracked(components.get("pit") or Pit(), "pit", {"update"})
    components["lap"] = Tracked(components.get("lap") or Lap(), "lap", set())
    podracer = instantiate(cfg.podracer)(**components)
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
            return state, podracer.evaluate(state, key, num_steps)[1]

        benchmarks = {
            "train": (train, train_key, podracer.batch_size),
            "evaluate": (evaluate, evaluate_key, num_steps),
        }
        for name, (fn, key, num_steps) in benchmarks.items():
            state, metrics = benchmark(
                fn, state, key, num_steps, cfg.num_trials, monitor
            )
            state, seconds = profile(directory, fn, state, key)
            metrics |= {f"profile/{scope}": value for scope, value in seconds.items()}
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
    (path,) = traced.rglob("*.xplane.pb")
    names = {}
    for dump in Path(HLO.name).glob("module_*after_optimizations.txt"):
        program = int(dump.name.split(".")[0].removeprefix("module_"))
        for line in dump.read_text().splitlines():
            instruction = re.match(r"\s+(?:ROOT )?%?([\w.\-]+) = ", line)
            op_name = re.search(r'op_name="([^"]*)"', line)
            if instruction and op_name:
                kernel = re.sub(r"[.\-]", "_", instruction.group(1))
                names[program, kernel] = op_name.group(1)
    seconds = collections.Counter()
    for plane in jax.profiler.ProfileData.from_file(str(path)).planes:
        if not plane.name.startswith("/device:"):
            continue
        for line in plane.lines:
            for event in line.events:
                program = int(dict(event.stats).get("program_id", -1))
                op_name = names.get((program, event.name), "")
                scope = SCOPE.findall(op_name)
                if scope:
                    seconds[scope[-1]] += event.duration_ns / 1e9
                elif event.name.startswith("memcpy") or "Memcpy" in event.name:
                    seconds["copies"] += event.duration_ns / 1e9
                else:
                    seconds["other"] += event.duration_ns / 1e9
    return state, dict(seconds)


SCOPE = re.compile(r"((?:algorithm|environment|dataset)\.\w+|pit|lap)(?=/|$)")


if __name__ == "__main__":
    main()
