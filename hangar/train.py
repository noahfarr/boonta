import time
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
    config_name="train",
)
def main(cfg):
    if cfg.num_processes > 1:
        jax.distributed.initialize(num_processes=cfg.num_processes)

    from boonta.loggers import MultiLogger
    from boonta.utils import load_checkpoint
    from hangar.system_monitor import SystemMonitor

    start = time.monotonic()
    scores = []
    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))

    num_updates = int(cfg.num_steps) // (podracer.batch_size * cfg.num_epochs)
    steps_per_epoch = num_updates * podracer.batch_size
    assert num_updates >= 1, (
        f"Expected num_steps ({cfg.num_steps}) over {cfg.num_epochs} epochs to "
        f"cover at least one update ({podracer.batch_size} steps) per epoch. "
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
        steps_per_epoch,
    )
    assert remainder == 0, (
        f"The checkpoint stopped at step {int(state.step)}, which is not an epoch "
        f"boundary of this run ({steps_per_epoch} steps per epoch)."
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

        reported, reported_step = time.monotonic(), start_epoch * steps_per_epoch
        for epoch in range(start_epoch, cfg.num_epochs):
            updates, returns = [], []
            for update in range(num_updates):
                monitor.start()
                state, logs = podracer.train(
                    state,
                    jax.random.fold_in(train_keys[epoch], update),
                    podracer.batch_size,
                )
                monitor.stop()
                logs = summarize(logs)
                updates.append(logs)
                step = (epoch * num_updates + update + 1) * podracer.batch_size
                data = {
                    name.replace("episode_statistics/", "training/"): value
                    for name, value in logs.items()
                }
                if time.monotonic() >= reported + 1.0 or update == num_updates - 1:
                    data |= monitor.metrics(num_steps=step - reported_step)
                    reported, reported_step = time.monotonic(), step
                logger.log(data, steps=np.array([step - podracer.batch_size, step]))
                if cfg.metric in data:
                    returns.append(np.asarray(data[cfg.metric]))

            logs = jax.tree.map(lambda *values: jnp.stack(values), *updates)
            log_artifacts(artifact_keys[epoch + 1], state, logs, step)
            if returns and np.isfinite(returns).any():
                scores.append(float(np.nanmean(returns)))
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)

    return {
        "score": scoring(scores) if scores else float("-inf"),
        "cost": time.monotonic() - start,
    }


if __name__ == "__main__":
    main()
