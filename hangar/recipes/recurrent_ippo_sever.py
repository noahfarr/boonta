import jax
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.environments.wrappers import (
    LogInfo,
    Mixture,
    RecordMultiAgentEpisodeStatistics,
)

from . import schedules
from .spatial import SpatialNetwork


def make(cfg):
    env_ids = cfg.environment.env_id
    if isinstance(env_ids, str):
        env_ids = [env_ids]
    variants = [
        environments.make(cfg.environment.namespace, env_id, kwargs=cfg.environment.get("kwargs"))
        for env_id in env_ids
    ]
    env = Mixture(variants[0], [variant.init for variant in variants])
    num_agents = env.num_agents
    _, sample_ts = jax.eval_shape(env.init, jax.random.key(0))
    info_keys = tuple(cfg.environment.get("info_keys", tuple(sample_ts.info.keys())))
    env = instantiate(cfg.environment.auto_reset, env)

    network = SpatialNetwork(
        torso=instantiate(cfg.stack),
        features=cfg.cell.features,
        channels=16,
    )
    learning_rate = schedules.learning_rate(
        cfg,
        batch_size=cfg.environment.num_envs
        * cfg.podracer.config.num_steps
        * num_agents,
    )
    weight_decay = cfg.optimizer.get("weight_decay")
    algorithm = RecurrentPPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adamw(learning_rate, weight_decay=weight_decay)
            if weight_decay
            else optax.adam(learning_rate),
        ),
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    if info_keys:
        env = LogInfo(env, keys=info_keys, tags=())
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
