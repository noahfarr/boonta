import json
import os
import pathlib
from functools import partial

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import lox
import numpy as np

from boonta.utils import mesh

import pilots
from menu import DATASETS, HYPERPARAMETERS

DATA = pathlib.Path(__file__).resolve().parent / "data"


def train(pilot, track, num_steps, seed=0):
    racer = pilots.anakin(pilot, track, HYPERPARAMETERS[pilot, track])
    jax.set_mesh(mesh(1))
    podracer = racer
    state = podracer.init(jax.random.key(seed))
    updates = num_steps // podracer.batch_size
    chunk = max(1, updates // 10)
    for index in range(0, updates, chunk):
        state, logs = podracer.train(
            state, jax.random.key(seed + index + 1), chunk * podracer.batch_size
        )
        returns = np.asarray(logs["episode_statistics/episode_return"])
        print(
            f"  {pilot} {track} update {index + chunk}: return {np.nanmean(returns):.2f}",
            flush=True,
        )
    return racer, state


def record(racer, state, size, seed):
    steps = -(-size // racer.environment.num_envs)

    @jax.jit
    @lox.spool
    def play(state, key):
        return jax.lax.scan(
            partial(racer.rollout, temperature=1.0), state, jax.random.split(key, steps)
        )

    (final_state, (timesteps, actions, _)), logs = play(state, jax.random.key(seed))
    all_timesteps = jax.tree.map(
        lambda steps, last: np.concatenate([np.asarray(steps), np.asarray(last)[None]]),
        timesteps,
        final_state.timestep,
    )
    flat = {
        "obs": np.asarray(all_timesteps.obs[:-1]).reshape(
            -1, *all_timesteps.obs.shape[2:]
        )[:size],
        "next_obs": np.asarray(all_timesteps.obs[1:]).reshape(
            -1, *all_timesteps.obs.shape[2:]
        )[:size],
        "action": np.asarray(actions).reshape(-1, *actions.shape[2:])[:size],
        "reward": np.asarray(all_timesteps.reward[1:]).reshape(-1)[:size],
        "terminated": np.asarray(all_timesteps.terminated[1:]).reshape(-1)[:size],
        "truncated": np.asarray(all_timesteps.truncated[1:]).reshape(-1)[:size],
    }
    returns = np.asarray(logs["episode_statistics/episode_return"])
    return flat, float(np.nanmean(returns)), int(np.sum(~np.isnan(returns)))


def pack(array):
    return np.packbits(array.astype(np.uint8).reshape(-1), bitorder="little").tobytes()


def binary(array):
    return set(np.unique(array).tolist()) <= {0, 1}


def write(track, flat, meta):
    obs, next_obs = flat["obs"], flat["next_obs"]
    packed = binary(obs) and binary(next_obs) and obs.ndim > 2
    fields = {
        "obs": obs.astype(np.uint8) if packed else obs.astype(np.float32),
        "next_obs": next_obs.astype(np.uint8)
        if packed
        else next_obs.astype(np.float32),
        "action": flat["action"].astype(np.int32),
        "reward": flat["reward"].astype(np.float32),
        "terminated": flat["terminated"].astype(np.bool_),
        "truncated": flat["truncated"].astype(np.bool_),
    }
    header = {"order": list(fields), "fields": {}, **meta}
    chunks, offset = [], 0
    for name, array in fields.items():
        as_bits = packed and name in ("obs", "next_obs")
        data = pack(array) if as_bits else array.tobytes()
        header["fields"][name] = {
            "offset": offset,
            "bytes": len(data),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "packed": as_bits,
        }
        chunks.append(data)
        offset += len(data)
        padding = (-offset) % 8
        chunks.append(b"\0" * padding)
        offset += padding
    DATA.mkdir(exist_ok=True)
    (DATA / f"{track}.bin").write_bytes(b"".join(chunks))
    (DATA / f"{track}.json").write_text(json.dumps(header, indent=1))
    print(f"  wrote {track}: {offset / 1e6:.2f} MB", flush=True)


def collect(track):
    spec = DATASETS[track]
    racer, state = train(spec["pilot"], track, spec["train_steps"])
    flat, episode_return, episodes = record(racer, state, spec["size"], seed=12345)
    meta = {
        "policy": spec["pilot"],
        "train_steps": spec["train_steps"],
        "size": spec["size"],
        "episodes": episodes,
        "episode_return": episode_return,
    }
    write(track, flat, meta)
