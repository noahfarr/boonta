import configparser
import ctypes
import functools
import os
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from boonta import Timestep
from boonta.utils import Array, Key
from boonta.utils.typing import Dtype

from .. import build, load, register_targets
from ..environment import Environment
from ..spaces import Space

DIRECTORY = Path(__file__).parent / "ffi"
SOURCE = DIRECTORY / "vendor" / "pufferlib"
DTYPES = (jnp.float32, jnp.uint8, jnp.int8, jnp.bfloat16, jnp.int32)


@dataclass(frozen=True)
class Game:
    observation_size: int
    dtype: jnp.dtype
    num_actions: int
    logs: tuple[str, ...]


@functools.cache
def _register(name: str) -> Game:
    header = f"vendor/pufferlib/ocean/{name}/{name}.h"
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"PufferLib is not downloaded, run {DIRECTORY / 'vendor.sh'} once"
        )
    if not (DIRECTORY / header).exists():
        games = sorted(path.parent.name for path in SOURCE.glob("ocean/*/*.h"))
        raise ValueError(f"PufferLib has no game {name!r}, expected one of {games}")
    library = f"lib{name}.so"
    sources = ["pool.h", "pool.c", "ffi.cc", "build.sh", header]
    build(DIRECTORY, library, sources, name)
    lib = load(DIRECTORY, library)
    numbers = (ctypes.c_int32 * 5)()
    names = ctypes.create_string_buffer(1 << 14)
    lib.pufferlib_describe(numbers, names, len(names))
    observation_size, kind, heads, num_actions, _ = numbers
    if heads != 1 or num_actions < 2:
        raise ValueError(f"{name} does not take one discrete action per step")
    register_targets(
        lib,
        {
            f"pufferlib_{name}_{part}": f"pufferlib_{part}"
            for part in ("init", "step", "close")
        },
    )
    logs = tuple(names.value.decode().split())
    return Game(observation_size, DTYPES[kind], num_actions, logs)


def _settings(name: str, overrides: dict) -> str:
    config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False)
    config.optionxform = str
    config.read([SOURCE / "config" / f"{file}.ini" for file in ("default", name)])
    settings = {**config["env"], **overrides}
    return "\n".join(
        f"{key}={float(value) if isinstance(value, bool) else value}"
        for key, value in settings.items()
    )


@struct.dataclass(frozen=True)
class PufferLibState:
    handle: Array
    mask: Array


class PufferLib(Environment):
    def __init__(
        self,
        name: str,
        num_envs: int,
        num_threads: int | None = None,
        dtype: Dtype | None = None,
        **settings,
    ):
        self.name = name
        self.num_envs = num_envs
        self.game = _register(name)
        self.dtype = jnp.dtype(dtype or self.game.dtype)
        bfloat16 = self.dtype != self.game.dtype
        if bfloat16 and (self.game.dtype, self.dtype) != (jnp.float32, jnp.bfloat16):
            raise ValueError(
                f"{name} writes {jnp.dtype(self.game.dtype)} observations, which "
                f"cannot be sent as {self.dtype}"
            )
        self._attributes = dict(
            num_envs=np.int64(num_envs),
            num_threads=np.int64(num_threads or os.cpu_count()),
            bfloat16=bfloat16,
            settings=_settings(name, settings),
        )

    def _call(self, part: str, *outputs: jax.ShapeDtypeStruct):
        handle = jax.ShapeDtypeStruct((1,), jnp.int32)
        return jax.ffi.ffi_call(
            f"pufferlib_{self.name}_{part}", (handle, *outputs), has_side_effect=True
        )

    def _leaf(self, dtype: jnp.dtype, *shape: int) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((self.num_envs, *shape), dtype)

    def _info(self, logs: Array) -> dict[str, Array]:
        return {name: logs[:, i] for i, name in enumerate(self.game.logs)}

    def init(self, key: Key) -> tuple[PufferLibState, Timestep]:
        game = self.game
        seed = jax.random.randint(key, (), 0, 2**30, jnp.int32)
        handle, obs, mask = self._call(
            "init",
            self._leaf(self.dtype, game.observation_size),
            self._leaf(jnp.uint8, game.num_actions),
        )(seed, **self._attributes)
        return PufferLibState(handle, mask.astype(bool)), Timestep(
            obs=obs,
            reward=jnp.zeros(self.num_envs, jnp.float32),
            terminated=jnp.ones(self.num_envs, bool),
            truncated=jnp.zeros(self.num_envs, bool),
            info=self._info(
                jnp.full((self.num_envs, len(game.logs)), jnp.nan, jnp.float32)
            ),
        )

    def step(
        self, key: Key, state: PufferLibState, action: Array
    ) -> tuple[PufferLibState, Timestep]:
        game = self.game
        handle, obs, reward, terminal, mask, logs = self._call(
            "step",
            self._leaf(self.dtype, game.observation_size),
            self._leaf(jnp.float32),
            self._leaf(jnp.float32),
            self._leaf(jnp.uint8, game.num_actions),
            self._leaf(jnp.float32, len(game.logs)),
        )(state.handle, jnp.asarray(action, jnp.float32))
        return PufferLibState(handle, mask.astype(bool)), Timestep(
            obs=obs,
            reward=reward,
            terminated=terminal > 0,
            truncated=jnp.zeros(self.num_envs, bool),
            info=self._info(logs),
        )

    def action_mask(self, state: PufferLibState) -> Array:
        return state.mask

    def close(self, state: PufferLibState) -> None:
        self._call("close")(state.handle)

    def observation_space(self) -> Space:
        low, high = -jnp.inf, jnp.inf
        if jnp.issubdtype(self.dtype, jnp.integer):
            limits = jnp.iinfo(self.dtype)
            low, high = limits.min, limits.max
        return Space((self.game.observation_size,), self.dtype, low, high)

    def action_space(self) -> Space:
        return Space((), jnp.int32, 0, self.game.num_actions - 1)


def make(env_id, **kwargs):
    return PufferLib(env_id, **kwargs)
