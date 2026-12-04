from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from hangar import resolvers  # noqa: F401


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="evaluate",
)
def main(cfg):
    from boonta.loggers import MultiLogger
    from boonta.utils import checkpoint_step, load_checkpoint, resolve_checkpoint
    from hangar import recipes

    podracer = recipes.make(cfg)
    algorithm, environment = podracer.algorithm, podracer.environment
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
    num_steps = environment.time_limit() + 1
    num_rollouts = -(-int(cfg.num_episodes) // int(cfg.environment.num_envs))

    init_key, evaluate_key, craft_key = jax.random.split(jax.random.key(cfg.seed), 3)
    path = resolve_checkpoint(cfg.checkpoint)
    state = load_checkpoint(path, podracer.init(init_key))
    step = checkpoint_step(path)
    if step is None:
        step = int(jax.device_get(state.algorithm_state.step)) * podracer.lap_size

    summarize = hasattr(podracer, "evaluate_summary")
    evaluate = podracer.evaluate_summary if summarize else podracer.evaluate
    try:
        logs = []
        for rollout_key in jax.random.split(evaluate_key, num_rollouts):
            _, rollout_logs = evaluate(state, rollout_key, num_steps, float(cfg.temperature))
            logs.append(rollout_logs)
        logs = jax.tree.map(lambda *values: np.stack(values), *logs)
        if summarize:
            with np.errstate(invalid="ignore", divide="ignore"):
                logs = jax.tree.map(
                    lambda values: values[..., 0].sum() / values[..., 1].sum(), logs
                )
        data = {
            name.replace("episode_statistics/", "evaluation/"): np.nanmean(
                value
            ).reshape(1, 1)
            for name, value in logs.items()
        }
        artisans = [instantiate(v) for v in (cfg.artisans or {}).values()]
        for key, artisan in zip(
            jax.random.split(craft_key, max(len(artisans), 1)), artisans
        ):
            logger.log_artifact(
                artisan.craft(key, algorithm, environment, state, logs), step
            )
        logger.log(data, steps=jnp.array([step, step]))
    finally:
        podracer.close(state)
        logger.finish()


if __name__ == "__main__":
    main()
