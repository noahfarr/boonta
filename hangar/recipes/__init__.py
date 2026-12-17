import importlib
import inspect
import pkgutil
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from hydra_zen import builds, store
from omegaconf import OmegaConf

from .. import resolvers  # noqa: F401 -- registers OmegaConf resolvers on import

ENVIRONMENT_CONFIGS = Path(__file__).parents[1] / "config" / "environment"


def environment_paths(prefix: str) -> list[str]:
    configs = [
        ENVIRONMENT_CONFIGS / f"{prefix}.yaml",
        *sorted((ENVIRONMENT_CONFIGS / prefix).rglob("*.yaml")),
    ]
    paths = [
        str(config.relative_to(ENVIRONMENT_CONFIGS).with_suffix(""))
        for config in configs
        if config.exists()
    ]
    assert paths, f"There is no environment config at {prefix}."
    return paths


def covering_settings(settings: dict, environment_path: str) -> list:
    return [
        settings[prefix]
        for prefix in sorted(settings, key=len)
        if prefix == "" or f"{environment_path}/".startswith(f"{prefix}/")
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
    prefixes = [environment] if isinstance(environment, str) else environment
    hyperparameters = hyperparameters or {}
    curricula = {"default": {}, **(curricula or {})}
    inputs = {
        name: f"${{{name}}}"
        for name, parameter in inspect.signature(make).parameters.items()
        if parameter.default is parameter.empty
    }
    defaults = [
        {"/podracer": podracer},
        *({f"/{group}": option} for group, option in (groups or {}).items()),
        "_self_",
    ]

    for prefix in prefixes:
        for environment_path in environment_paths(prefix):
            for curriculum, curriculum_hyperparameters in curricula.items():
                curriculum_settings = covering_settings(
                    curriculum_hyperparameters, environment_path
                )
                if curriculum != "default" and not curriculum_settings:
                    continue

                settings = OmegaConf.to_container(
                    OmegaConf.merge(
                        {},
                        *covering_settings(hyperparameters, environment_path),
                        *curriculum_settings,
                    )
                )
                knobs = settings.pop("recipe", {})
                config = {
                    "defaults": list(defaults),
                    "recipe": builds(
                        make,
                        populate_full_signature=True,
                        hydra_recursive=False,
                        **inputs,
                        **knobs,
                    ),
                    **settings,
                }
                if search_space is not None:
                    config["search_space"] = OmegaConf.to_container(
                        OmegaConf.merge(search_space, settings.get("search_space", {}))
                    )

                store(
                    config,
                    group=f"recipe/{algorithm}/{environment_path}",
                    name=curriculum,
                    package="_global_",
                )


def make(cfg, wrap=lambda components: components):
    if "recipe" not in cfg:
        choices = HydraConfig.get().runtime.choices
        raise ValueError(
            f"There is no recipe for algorithm={choices.algorithm}, "
            f"environment={choices.environment}, curriculum={choices.curriculum}."
        )
    return instantiate(cfg.podracer)(**wrap(instantiate(cfg.recipe)))


def load_agent(run: str):
    import jax

    from boonta.artifacts.trueskill import Agent
    from boonta.utils import load_checkpoint

    folder = next(
        folder
        for folder in (Path(run), *Path(run).parents)
        if (folder / ".hydra").is_dir()
    )
    podracer = make(OmegaConf.load(folder / ".hydra" / "config.yaml"))
    template = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
        jax.eval_shape(podracer.init, jax.random.key(0)),
    )
    state = load_checkpoint(run, template)
    return Agent(podracer.algorithm, state.algorithm_state)


for module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module.name}")

store.add_to_hydra_store(overwrite_ok=True)
