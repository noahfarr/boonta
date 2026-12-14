from typing import Protocol

import jax

from boonta.artifacts import Artifact
from boonta.utils import PyTree


class Logger(Protocol):
    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None: ...
    def log_summary(self, data: PyTree, **kwargs) -> None: ...
    def log_artifact(self, artifact: Artifact, step: int, **kwargs) -> None: ...
    def finish(self) -> None: ...


class MultiLogger:
    def __init__(self, loggers: list[Logger]):
        self.loggers = loggers

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        data, steps = jax.device_get((data, steps))
        for logger in self.loggers:
            logger.log(data, steps, **kwargs)

    def log_summary(self, data: PyTree, **kwargs) -> None:
        data = jax.device_get(data)
        for logger in self.loggers:
            logger.log_summary(data, **kwargs)

    def log_artifact(self, artifact: Artifact, step: int, **kwargs) -> None:
        for logger in self.loggers:
            logger.log_artifact(artifact, step, **kwargs)

    def finish(self) -> None:
        error = None
        for logger in self.loggers:
            try:
                logger.finish()
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error
