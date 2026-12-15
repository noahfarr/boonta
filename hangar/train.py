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

    from boonta.artifacts import Metrics
    from boonta.loggers import MultiLogger
    from boonta.utils import load_checkpoint
    from hangar.system_monitor import SystemMonitor

    start = time.monotonic()
    episode_returns = []
    jax.set_mesh(None)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))

    num_epochs = int(cfg.num_steps) // podracer.batch_size
    assert num_epochs >= 1, (
        f"Expected num_steps ({cfg.num_steps}) to cover at least one epoch "
        f"({podracer.batch_size} steps). Increase num_steps or decrease num_envs "
        f"or podracer.rollout_length."
    )
    artifact_interval = max(num_epochs // cfg.num_artifacts, 1)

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

    assert int(state.step) % podracer.batch_size == 0, (
        f"The checkpoint stopped at step {int(state.step)}, which is not a whole "
        f"number of epochs of this run ({podracer.batch_size} steps each)."
    )

    artifacts = [instantiate(v) for v in (cfg.artifacts or {}).values()]
    scoring = instantiate(cfg.scoring)

    def log_artifacts(key, state, logs, step):
        metrics = {}
        for artifact_key, artifact in zip(
            jax.random.split(key, max(len(artifacts), 1)), artifacts
        ):
            crafted = artifact(artifact_key, podracer, state, logs)
            if isinstance(crafted, Metrics):
                metrics |= crafted.data
            else:
                logger.log_artifact(crafted, step)
        return metrics

    summarize = jax.jit(lambda logs: jax.tree.map(jnp.nanmean, logs))

    try:
        if int(state.step) == 0:
            data = monitor.metrics(num_steps=0)
            data |= log_artifacts(jax.random.fold_in(artifact_key, 0), state, {}, 0)
            logger.log(data, steps=jnp.array([0, 0]))

        for epoch in range(int(state.step) // podracer.batch_size, num_epochs):
            monitor.start()
            state, logs = podracer.train(
                state, jax.random.fold_in(train_key, epoch), podracer.batch_size
            )
            logs = jax.block_until_ready(summarize(logs))
            monitor.stop()
            step = (epoch + 1) * podracer.batch_size
            data = {
                name.replace("episode_statistics/", "training/"): value
                for name, value in logs.items()
            } | monitor.metrics(num_steps=podracer.batch_size)
            if (epoch + 1) % artifact_interval == 0 or epoch == num_epochs - 1:
                data |= log_artifacts(
                    jax.random.fold_in(artifact_key, step), state, logs, step
                )
            logger.log(data, steps=np.array([step - podracer.batch_size, step]))
            episode_returns.append(
                float(np.asarray(data.get(cfg.metric, np.nan)).mean())
            )
    finally:
        podracer.close(state)
        logger.finish()
        jax.set_mesh(None)

    scores = [
        float(np.nanmean(returns))
        for returns in np.array_split(np.asarray(episode_returns), cfg.num_artifacts)
        if np.isfinite(returns).any()
    ]
    return {
        "score": scoring(scores) if scores else float("-inf"),
        "cost": time.monotonic() - start,
    }


if __name__ == "__main__":
    main()
