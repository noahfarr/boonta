import os

import jax
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf


def trial():
    return OmegaConf.select(HydraConfig.get(), "job.num", default=0)


OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("trial", trial)
OmegaConf.register_new_resolver("device_count", jax.device_count)
OmegaConf.register_new_resolver("cpu_count", lambda: len(os.sched_getaffinity(0)))
