"""Recipes, and the `recipe` configs that pick one for a run.

A recipe module defines `make(cfg, **knobs)` and calls `recipe(...)` to say which
algorithm and environments it serves and their hyperparameters. Each call stores
one config per environment and curriculum under
`recipe/<algorithm>/<environment>/<curriculum>`, which `train.yaml` selects with
`recipe: ${algorithm}/${environment}/${curriculum}`. A combination no recipe
serves has no such config, so Hydra rejects it while composing.
"""

import importlib
import pkgutil
from pathlib import Path

from hydra.utils import get_method, instantiate
from hydra_zen import builds, store

from .. import resolvers  # noqa: F401 -- registers OmegaConf resolvers on import

ENVIRONMENTS = Path(__file__).parents[1] / "config" / "environment"


def environments(prefix: str) -> list[str]:
    """The environment options at `prefix`, a config or a directory of them."""
    found = [prefix] if (ENVIRONMENTS / f"{prefix}.yaml").exists() else []
    folder = ENVIRONMENTS / prefix
    if folder.is_dir():
        found += sorted(
            str(path.relative_to(ENVIRONMENTS).with_suffix(""))
            for path in folder.rglob("*.yaml")
        )
    assert found, f"there is no environment config at {prefix}"
    return found


def merge(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            value = merge(merged[key], value)
        merged[key] = value
    return merged


def covers(key: str, path: str) -> bool:
    return key == "" or path == key or path.startswith(f"{key}/")


def covering(entries: dict, path: str) -> dict:
    """Every entry of `entries` that covers `path`, merged from the broadest down."""
    values = {}
    for key in sorted(entries, key=lambda key: len(key.split("/")) if key else 0):
        if covers(key, path):
            values = merge(values, entries[key])
    return values


def recipe(
    make,
    algorithm: str,
    environment: str | list[str],
    *,
    hyperparameters: dict | None = None,
    curricula: dict | None = None,
    groups: dict | None = None,
    optimizer: str | None = "adam",
    schedule: str = "constant",
    transforms: list[str] = ("clip_by_global_norm",),
    search_space: str | None = None,
):
    """Serve `algorithm` on every environment under `environment` with `make`.

    `hyperparameters` maps an environment path to the settings it needs, applied from the
    broadest path down, so `"gymnax/minatar"` covers every MinAtar game and
    `"gymnax/minatar/asterix"` adds to it. `""` covers every environment.
    Settings under `recipe` set the knobs of `make`. `curricula` maps a curriculum
    other than `default` to hyperparameters of its own, applied on top, and the
    curriculum is offered only where they cover the environment. `groups` picks
    config groups for these runs only, such as `{"dataset": "fineweb"}` or
    `{"intrinsic_reward": None}`. `optimizer`, `schedule` and `transforms` pick
    the options of `optimizer`, `optimizer/schedule` and `optimizer/transforms`.
    An algorithm with one optimizer per network, such as SAC, mounts them in its
    own config, and its recipes pass `optimizer=None`.
    """
    prefixes = [environment] if isinstance(environment, str) else environment
    curricula = {"default": {}, **(curricula or {})}
    defaults = []
    if optimizer is not None:
        defaults += [
            {"/optimizer": optimizer},
            {"/optimizer/schedule": schedule},
            {"/optimizer/transforms": list(transforms)},
        ]
    defaults += [{f"/{group}": option} for group, option in (groups or {}).items()]
    if search_space is not None:
        defaults.append({"/search_space": search_space})

    for prefix in prefixes:
        for path in environments(prefix):
            for curriculum, extra in curricula.items():
                if curriculum != "default" and not any(covers(key, path) for key in extra):
                    continue
                values = merge(covering(hyperparameters or {}, path), covering(extra, path))
                knobs = values.pop("recipe", {})
                node = {
                    "defaults": [*defaults, "_self_"],
                    "recipe": builds(
                        make, populate_full_signature=True, zen_exclude=("cfg",), **knobs
                    ),
                    **values,
                }
                store(
                    node,
                    group=f"recipe/{algorithm}/{path}",
                    name=curriculum,
                    package="_global_",
                )


def components(cfg) -> dict:
    """What the recipe `cfg.recipe` names builds: the podracer's arguments."""
    make = get_method(cfg.recipe._target_)
    knobs = {name: cfg.recipe[name] for name in cfg.recipe if name != "_target_"}
    return make(cfg, **knobs)


def make(cfg):
    """Build the podracer that `cfg.recipe` names."""
    return instantiate(cfg.podracer)(**components(cfg))


for module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module.name}")

store.add_to_hydra_store(overwrite_ok=True)
