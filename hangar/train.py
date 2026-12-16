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

    num_updates = int(cfg.num_steps) // podracer.batch_size
    assert num_updates >= 1, (
        f"Expected num_steps ({cfg.num_steps}) to cover at least one update "
        f"({podracer.batch_size} steps). Increase num_steps or decrease num_envs "
        f"or podracer.rollout_length."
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

    start_update, remainder = divmod(
        int(jax.device_get(state.step)), podracer.batch_size
    )
    assert remainder == 0, (
        f"The checkpoint stopped at step {int(state.step)}, which is not a whole "
        f"number of updates of this run ({podracer.batch_size} steps each)."
    )

    artifacts = [
        instantiate(v) for name, v in cfg.artifacts.items() if name != "interval"
    ]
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
        if start_update == 0:
            logger.log(monitor.metrics(num_steps=0), steps=jnp.array([0, 0]))
            log_artifacts(jax.random.fold_in(artifact_key, 0), state, {}, 0)

        window, returns = [], []
        for update in range(start_update, num_updates):
            monitor.start()
            state, logs = podracer.train(
                state, jax.random.fold_in(train_key, update), podracer.batch_size
            )
            logs = jax.block_until_ready(summarize(logs))
            monitor.stop()
            step = (update + 1) * podracer.batch_size
            data = {
                name.replace("episode_statistics/", "training/"): value
                for name, value in logs.items()
            } | monitor.metrics(num_steps=podracer.batch_size)
            logger.log(data, steps=np.array([step - podracer.batch_size, step]))
            window.append(logs)
            if cfg.metric in data:
                returns.append(np.asarray(data[cfg.metric]))

            if (
                step % cfg.artifacts.interval < podracer.batch_size
                or update == num_updates - 1
            ):
                logs = jax.tree.map(lambda *values: jnp.stack(values), *window)
                log_artifacts(jax.random.fold_in(artifact_key, step), state, logs, step)
                if returns and np.isfinite(returns).any():
                    scores.append(float(np.nanmean(returns)))
                window, returns = [], []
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
