from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from hangar import recipes


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="evaluate",
)
def main(cfg):
    if cfg.num_processes > 1:
        jax.distributed.initialize(num_processes=cfg.num_processes)

    from boonta.loggers import MultiLogger
    from boonta.utils import load_checkpoint, resolve_checkpoints
    from hangar.system_monitor import SystemMonitor

    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))
    environment = podracer.environment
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
    monitor = SystemMonitor()
    steps_per_round = environment.num_envs * environment.num_agents
    num_steps = (
        (environment.time_limit() + 1) * steps_per_round
        if cfg.num_steps is None
        else int(cfg.num_steps)
    )
    num_steps -= num_steps % steps_per_round

    init_key, evaluate_key, artifact_key = jax.random.split(jax.random.key(cfg.seed), 3)
    initial = podracer.init(init_key)
    state = initial
    artifacts = [instantiate(v) for v in (cfg.artifacts or {}).values()]
    checkpoints = (
        [None] if cfg.checkpoint is None else resolve_checkpoints(cfg.checkpoint)
    )

    try:
        for checkpoint in checkpoints:
            state = load_checkpoint(checkpoint, initial)
            step = int(jax.device_get(state.step))
            monitor.start()
            _, logs = podracer.evaluate(state, evaluate_key, num_steps)
            data = {
                name.replace("episode_statistics/", "evaluation/"): np.nanmean(value)
                for name, value in logs.items()
            }
            monitor.stop()
            for key, artifact in zip(
                jax.random.split(artifact_key, max(len(artifacts), 1)), artifacts
            ):
                logger.log_artifact(artifact(key, podracer, state, logs), step)
            data |= monitor.metrics(num_steps=num_steps)
            logger.log(data, steps=jnp.array([step, step]))
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)


if __name__ == "__main__":
    main()
