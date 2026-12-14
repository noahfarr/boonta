"""Time one MPI configuration: python time_mpi.py DTYPE WM REMAT NUM_IMAGINED HORIZON POLICY_UPDATES"""
import json
import sys
import time
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

dtype_name, wm, remat, num_imagined, horizon, policy_updates = sys.argv[1:7]
dtype = {"fp32": jnp.float32, "bf16": jnp.bfloat16}[dtype_name]
wm_sizes = [int(s) for s in wm.split("x")[1:]] * int(wm.split("x")[0])  # "3x512" -> [512, 512, 512]

import hangar.recipes.mpi_mujoco as recipe_module


def mlp(sizes, outputs=None):
    if list(sizes) == [512, 512, 512]:  # the recipe's dynamics network
        sizes = wm_sizes
    layers = [layer for size in sizes for layer in (nn.Dense(size, dtype=dtype), nn.LayerNorm(dtype=dtype), nn.elu)]
    return nn.Sequential(layers + ([nn.Dense(outputs, dtype=jnp.float32)] if outputs else []))


recipe_module.mlp = mlp
if remat == "off":
    jax.checkpoint = lambda f, *args, **kwargs: f

from hangar import recipes

config_dir = str(Path.home() / "boonta-mpi/hangar/config")
with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose(
        "train",
        overrides=[
            "algorithm=mpi",
            "environment=mujoco_playground/dm_control_suite/cheetah_run",
            "seed=0",
            f"algorithm.num_imagined={num_imagined}",
            f"algorithm.horizon={horizon}",
            f"algorithm.policy_updates={policy_updates}",
            "buffer.min_length_time_axis=8",
            *sys.argv[7:],
        ],
    )

jax.set_mesh(None)
podracer = recipes.make(cfg)
jax.set_mesh(instantiate(cfg.mesh))
state = podracer.init(jax.random.key(0))

n = 10
begin = time.monotonic()
for i in range(2):  # the first two calls compile
    state, _ = podracer.train(state, jax.random.key(i), n)
    jax.block_until_ready(state)
compile_time = time.monotonic() - begin

begin = time.monotonic()
for i in range(2, 5):
    state, _ = podracer.train(state, jax.random.key(i), n)
jax.block_until_ready(state)
per_update = (time.monotonic() - begin) / (3 * n)

result = dict(
    dtype=dtype_name, wm=wm, remat=remat, num_imagined=int(num_imagined), horizon=int(horizon),
    policy_updates=int(policy_updates), per_update_s=per_update, compile_s=compile_time,
    real_sps=podracer.batch_size / per_update,
    peak_gb=(jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30,
)
print("RESULT", json.dumps(result), flush=True)
