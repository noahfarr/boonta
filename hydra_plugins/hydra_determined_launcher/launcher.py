try:
    from ._launcher import (
        DeterminedExecutor,
        DeterminedInfoWatcher,
        DeterminedJob,
        DeterminedJobEnvironment,
        DeterminedSubmititLauncher,
        merge,
    )

    __all__ = [
        "DeterminedExecutor",
        "DeterminedInfoWatcher",
        "DeterminedJob",
        "DeterminedJobEnvironment",
        "DeterminedSubmititLauncher",
        "merge",
    ]
except ModuleNotFoundError as error:
    if error.name not in {"submitit", "hydra_plugins.hydra_submitit_launcher"}:
        raise
