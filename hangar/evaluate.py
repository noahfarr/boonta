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
    from boonta.loggers import MultiLogger
    from boonta.utils import SystemMonitor, load_checkpoint, resolve_checkpoint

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

    init_key, evaluate_key, craft_key = jax.random.split(jax.random.key(cfg.seed), 3)
    state = podracer.init(init_key)
    if cfg.checkpoint is not None:
        state = load_checkpoint(resolve_checkpoint(cfg.checkpoint), state)
    step = int(jax.device_get(state.algorithm_state.step))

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
            name.replace("episode_statistics/", "evaluation/"): np.nanmean(
                value
            ).reshape(1, 1)
            for name, value in logs.items()
        }
        monitor.stop()
        artisans = [instantiate(v) for v in (cfg.artisans or {}).values()]
        for key, artisan in zip(
            jax.random.split(craft_key, max(len(artisans), 1)), artisans
        ):
            logger.log_artifact(
                artisan.craft(key, podracer, state, logs), step
            )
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
