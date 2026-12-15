import time
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf

from hangar import recipes


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent / "config"),
    config_name="train",
)
def main(cfg):
    if cfg.num_processes > 1:
        jax.distributed.initialize(num_processes=cfg.num_processes)

    from boonta.loggers import MultiLogger
    from boonta.utils import load_checkpoint
    from hangar.debrief import debrief
    from hangar.system_monitor import SystemMonitor

    start = time.monotonic()
    scores = []
    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))

    num_updates = int(cfg.num_steps) // (podracer.batch_size * cfg.num_epochs)
    assert num_updates >= 1, (
        f"num_steps ({cfg.num_steps}) over {cfg.num_epochs} "
        f"epochs is less than one update ({podracer.batch_size} steps) per epoch. "
        f"Increase num_steps or decrease num_envs, podracer.rollout_length or num_epochs."
    )

    config = OmegaConf.to_container(cfg, resolve=True)

    logger = MultiLogger(
        [
            instantiate(
                v,
                cfg=config,
                total_timesteps=int(cfg.num_steps),
                _recursive_=False,
                _convert_="all",
            )
            for v in (cfg.loggers or {}).values()
        ]
    )

    monitor = SystemMonitor()

    key = jax.random.key(cfg.seed)
    init_key, train_key, artifact_key = jax.random.split(key, 3)

    state = load_checkpoint(cfg.checkpoint, podracer.init(init_key))
    params = getattr(state.algorithm_state, "params", None)
    if params is not None:
        logger.log_summary(
            {"Params": sum(np.size(leaf) for leaf in jax.tree.leaves(params))}
        )

    start_epoch, remainder = divmod(
        int(jax.device_get(state.step)),
        num_updates * podracer.batch_size,
    )
    assert remainder == 0, (
        f"the checkpoint stopped at step {int(state.step)}, which is not "
        f"an epoch boundary of this run ({num_updates * podracer.batch_size} steps per epoch)"
    )

    train_keys = jax.random.split(train_key, cfg.num_epochs)
    artifact_keys = jax.random.split(artifact_key, cfg.num_epochs + 1)

    artifacts = [instantiate(v) for v in (cfg.artifacts or {}).values()]
    scoring = instantiate(cfg.scoring)

    def log_artifacts(key, state, logs, step):
        if not artifacts:
            return
        for artifact_key, artifact in zip(
            jax.random.split(key, len(artifacts)), artifacts
        ):
            logger.log_artifact(artifact(artifact_key, podracer, state, logs), step)

    summarize = jax.jit(lambda logs: jax.tree.map(jnp.nanmean, logs))

    try:
        data = {}
        if start_epoch == 0:
            data = monitor.metrics(num_steps=0)
            logger.log(data, steps=jnp.array([0, 0]))
            log_artifacts(artifact_keys[0], state, {}, 0)

        for epoch in range(start_epoch, cfg.num_epochs):
            monitor.start()
            state, logs = podracer.train(state, train_keys[epoch], num_updates)
            logs = summarize(logs)
            data = {
                name.replace("episode_statistics/", "training/"): np.nanmean(value)
                for name, value in logs.items()
            }
            monitor.stop()

            steps = (
                np.array([epoch, epoch + 1], dtype=np.int64)
                * num_updates
                * podracer.batch_size
            )
            log_artifacts(artifact_keys[epoch + 1], state, logs, int(steps.max()))

            data |= monitor.metrics(num_steps=num_updates * podracer.batch_size)
            logger.log(data, steps=steps)

            returns = data.get(cfg.metric)
            if returns is not None and np.isfinite(returns).any():
                scores.append(float(np.nanmean(returns)))
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)

    result = {
        "score": scoring(scores) if scores else float("-inf"),
        "cost": time.monotonic() - start,
    }
    if jax.process_index() == 0:
        hydra_cfg = HydraConfig.get()
        debrief(hydra_cfg.runtime.output_dir, list(hydra_cfg.overrides.task))
    return result


if __name__ == "__main__":
    main()
