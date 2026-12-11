import importlib
import inspect
import pkgutil
from pathlib import Path

from hydra.utils import instantiate
from hydra_zen import builds, store
from omegaconf import OmegaConf

from .. import resolvers  # noqa: F401 -- registers OmegaConf resolvers on import

ENVIRONMENTS = Path(__file__).parents[1] / "config" / "environment"


def environments(prefix: str) -> list[str]:
    files = [ENVIRONMENTS / f"{prefix}.yaml", *sorted((ENVIRONMENTS / prefix).rglob("*.yaml"))]
    found = [str(file.relative_to(ENVIRONMENTS).with_suffix("")) for file in files if file.exists()]
    assert found, f"there is no environment config at {prefix}"
    return found


def covering(entries: dict, path: str) -> list:
    return [
        entries[key]
        for key in sorted(entries, key=len)
        if key == "" or f"{path}/".startswith(f"{key}/")
    ]


def recipe(
    make,
    algorithm: str,
    environment: str | list[str],
    *,
    podracer: str = "anakin",
    hyperparameters: dict | None = None,
    curricula: dict | None = None,
    groups: dict | None = None,
    search_space: dict | None = None,
):
    inputs = {
        name: f"${{{name}}}"
        for name, parameter in inspect.signature(make).parameters.items()
        if parameter.default is parameter.empty
    }
    defaults = [{"/podracer": podracer}, *({f"/{group}": option} for group, option in (groups or {}).items()), "_self_"]
    space = {"search_space": search_space} if search_space else {}
    curricula = {"default": {}, **(curricula or {})}

    for prefix in [environment] if isinstance(environment, str) else environment:
        for path in environments(prefix):
            for curriculum, extra in curricula.items():
                if curriculum != "default" and not covering(extra, path):
                    continue
                values = OmegaConf.to_container(
                    OmegaConf.merge({}, *covering(hyperparameters or {}, path), *covering(extra, path))
                )
                knobs = values.pop("recipe", {})
                node = builds(make, populate_full_signature=True, hydra_recursive=False, **inputs, **knobs)
                store(
                    {"defaults": list(defaults), "recipe": node, **values, **space},
                    group=f"recipe/{algorithm}/{path}",
                    name=curriculum,
                    package="_global_",
                )


def make(cfg):
    return instantiate(cfg.podracer)(**instantiate(cfg.recipe))


for module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module.name}")

store.add_to_hydra_store(overwrite_ok=True)
