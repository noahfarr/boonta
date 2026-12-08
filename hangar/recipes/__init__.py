import importlib
import inspect
import pkgutil
from pathlib import Path

from hydra.utils import instantiate
from hydra_zen import builds, store

from .. import resolvers  # noqa: F401 -- registers OmegaConf resolvers on import

ENVIRONMENTS = Path(__file__).parents[1] / "config" / "environment"


def recipe(
    make,
    algorithm: str,
    environment: str | list[str],
    *,
    podracer: str = "anakin",
    hyperparameters: dict | None = None,
    curricula: dict | None = None,
    groups: dict | None = None,
    search_space: str | None = None,
):
    def environments(prefix):
        found = [prefix] if (ENVIRONMENTS / f"{prefix}.yaml").exists() else []
        folder = ENVIRONMENTS / prefix
        if folder.is_dir():
            found += sorted(
                str(path.relative_to(ENVIRONMENTS).with_suffix(""))
                for path in folder.rglob("*.yaml")
            )
        assert found, f"there is no environment config at {prefix}"
        return found

    def merge(base, update):
        merged = dict(base)
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                value = merge(merged[key], value)
            merged[key] = value
        return merged

    def covers(key, path):
        return key == "" or path == key or path.startswith(f"{key}/")

    def covering(entries, path):
        values = {}
        for key in sorted(entries, key=lambda key: len(key.split("/")) if key else 0):
            if covers(key, path):
                values = merge(values, entries[key])
        return values

    prefixes = [environment] if isinstance(environment, str) else environment
    inputs = {
        name: f"${{{name}}}"
        for name, parameter in inspect.signature(make).parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    curricula = {"default": {}, **(curricula or {})}
    defaults = [{"/podracer": podracer}]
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
                        make,
                        populate_full_signature=True,
                        hydra_recursive=False,
                        **inputs,
                        **knobs,
                    ),
                    **values,
                }
                store(
                    node,
                    group=f"recipe/{algorithm}/{path}",
                    name=curriculum,
                    package="_global_",
                )


def make(cfg):
    return instantiate(cfg.podracer)(**instantiate(cfg.recipe))


for module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module.name}")

store.add_to_hydra_store(overwrite_ok=True)
