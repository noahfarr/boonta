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
    from boonta.utils import load_checkpoint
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
    num_steps = environment.time_limit() + 1
    num_rollouts = -(-int(cfg.num_episodes) // int(cfg.environment.num_envs))

    init_key, evaluate_key, artifact_key = jax.random.split(jax.random.key(cfg.seed), 3)
    state = load_checkpoint(cfg.checkpoint, podracer.init(init_key))
    step = int(jax.device_get(state.step))

    try:
        monitor.start()
        _, logs = zip(
            *(
                podracer.evaluate(state, rollout_key, num_steps)
                for rollout_key in jax.random.split(evaluate_key, num_rollouts)
            )
        )
        logs = jax.tree.map(lambda *values: np.stack(values), *logs)
        data = {
            name.replace("episode_statistics/", "evaluation/"): np.nanmean(value)
            for name, value in logs.items()
        }
        monitor.stop()
        artifacts = [instantiate(v) for v in (cfg.artifacts or {}).values()]
        for key, artifact in zip(
            jax.random.split(artifact_key, max(len(artifacts), 1)), artifacts
        ):
            logger.log_artifact(artifact(key, podracer, state, logs), step)
        data |= monitor.metrics(
            num_steps=num_rollouts * int(cfg.environment.num_envs) * num_steps
        )
        logger.log(data, steps=jnp.array([step, step]))
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)


if __name__ == "__main__":
    main()
