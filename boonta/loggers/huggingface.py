import logging
import operator
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
from huggingface_hub import HfApi

from boonta.artifacts import Checkpoint
from boonta.utils import PyTree


class HuggingFaceLogger:
    def __init__(
        self,
        repo_id: str,
        path_in_repo: str = "",
        repo_type: str = "model",
        private: bool = False,
        token: str | None = None,
        interval: int = 1,
        best: bool = True,
        best_mode: str = "max",
        **kwargs,
    ):
        if best_mode not in ("max", "min"):
            raise ValueError(
                f"Expected best_mode to be 'max' or 'min', got {best_mode!r}."
            )
        if interval < 1:
            raise ValueError(f"Expected interval to be at least 1, got {interval}.")
        self.repo_id = repo_id
        self.path_in_repo = path_in_repo.strip("/")
        self.repo_type = repo_type
        self.interval = interval
        self.best = best
        self.better = operator.gt if best_mode == "max" else operator.lt
        self.best_score: float | None = None
        self.count = 0
        self.api = None
        self.executor = None
        self.futures = []

        if jax.process_index() != 0:
            return

        logging.getLogger("absl").setLevel(logging.WARNING)
        self.api = HfApi(token=token)
        self.api.create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            private=private,
            exist_ok=True,
        )
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="huggingface"
        )

    def log(self, data: PyTree, steps: PyTree, **kwargs) -> None:
        pass

    def log_summary(self, data: PyTree, **kwargs) -> None:
        pass

    def log_artifact(self, artifact, step: int, **kwargs) -> None:
        if (
            jax.process_index() != 0
            or not isinstance(artifact, Checkpoint)
            or not artifact.data
        ):
            return
        for future in [f for f in self.futures if f.done()]:
            self.futures.remove(future)
            future.result()
        save_now = self.count % self.interval == 0
        self.count += 1
        if not save_now:
            return
        slots = ["latest"]
        if self.best and (
            self.best_score is None
            or (
                np.isfinite(artifact.score)
                and (
                    not np.isfinite(self.best_score)
                    or self.better(artifact.score, self.best_score)
                )
            )
        ):
            self.best_score = artifact.score
            slots.append("best")
        data = jax.device_get(artifact.data)
        step = int(step)

        def upload():
            with tempfile.TemporaryDirectory(prefix="boonta-hf-") as staging:
                clean = jax.tree.map(
                    lambda leaf: None if getattr(leaf, "size", 1) == 0 else leaf, data
                )
                options = ocp.options.MultiprocessingOptions(
                    active_processes={0},
                    barrier_sync_key_prefix="huggingface",
                )
                with ocp.StandardCheckpointer(
                    multiprocessing_options=options
                ) as checkpointer:
                    checkpointer.save(Path(staging) / str(step), clean)
                    checkpointer.wait_until_finished()
                for slot in slots:
                    self.api.upload_folder(
                        folder_path=staging,
                        repo_id=self.repo_id,
                        repo_type=self.repo_type,
                        path_in_repo=f"{self.path_in_repo}/{slot}".lstrip("/"),
                        delete_patterns="*",
                        commit_message=f"Upload {slot} checkpoint at step {step}",
                    )

        self.futures.append(self.executor.submit(upload))

    def finish(self) -> None:
        if self.executor is None:
            return
        try:
            for future in self.futures:
                future.result()
        finally:
            self.futures.clear()
            self.executor.shutdown(wait=True)
