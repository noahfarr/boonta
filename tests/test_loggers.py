import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from boonta.artifacts import Checkpoint, Metrics, Text, Video
from boonta.loggers import (
    ConsoleLogger,
    DashboardLogger,
    FileLogger,
    MultiLogger,
    OrbaxLogger,
)


def log_scores(directory, scores, **options):
    logger = OrbaxLogger(directory=str(directory), max_to_keep=len(scores), **options)
    for step, score in enumerate(scores, start=1):
        weights = {"params": {"w": jnp.full((2,), score)}}
        logger.log_artifact(Checkpoint("checkpoint", weights, score=score), step)
    logger.finish()


def kept(directory):
    return sorted(path.name for path in directory.iterdir() if path.name.isdigit())


@pytest.mark.parametrize(
    "options, best",
    [({}, ["2"]), ({"best_mode": "min"}, ["1"]), ({"best_to_keep": 2}, ["2", "3"])],
    ids=["max", "min", "two"],
)
def test_the_orbax_logger_counts_its_best_checkpoints_apart_from_its_latest(
    tmp_path, options, best
):
    log_scores(tmp_path, [1.0, 3.0, 2.0], **options)

    assert kept(tmp_path / "latest") == ["1", "2", "3"]
    assert kept(tmp_path / "best") == best


def test_the_orbax_logger_saves_only_checkpoints(tmp_path):
    logger = OrbaxLogger(directory=str(tmp_path))
    logger.log_artifact(Video("episode", np.zeros((3, 8, 8), np.uint8)), step=1)
    logger.finish()

    assert kept(tmp_path / "latest") == []
    assert kept(tmp_path / "best") == []


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_file_logger_gives_every_metric_one_row_per_logged_step(tmp_path):
    logger = FileLogger(directory=tmp_path)
    logger.log({"monitor/SPS": np.array([[0.0]])}, steps=np.array([0, 0]))
    logger.log(
        {
            "monitor/SPS": np.array([[5.0]]),
            "training/episode_return": np.array([[1.0, 3.0]]),
        },
        steps=np.array([0, 100]),
    )
    logger.log(
        {"training/episode_return": np.array([[4.0]])}, steps=np.array([100, 200])
    )
    logger.finish()

    assert rows(tmp_path / "metrics.jsonl") == [
        {"step": 0, "monitor/SPS": 0.0},
        {"step": 100, "monitor/SPS": 5.0, "training/episode_return": 2.0},
        {"step": 200, "training/episode_return": 4.0},
    ]


def test_the_file_logger_writes_each_row_as_it_logs_and_appends_on_resume(tmp_path):
    logger = FileLogger(directory=tmp_path)
    logger.log({"loss": np.array([1.0])}, steps=np.array([0, 100]))
    assert rows(tmp_path / "metrics.jsonl") == [{"step": 100, "loss": 1.0}]
    logger.finish()

    resumed = FileLogger(directory=tmp_path)
    resumed.log({"loss": np.array([2.0])}, steps=np.array([100, 200]))
    resumed.finish()
    assert rows(tmp_path / "metrics.jsonl") == [
        {"step": 100, "loss": 1.0},
        {"step": 200, "loss": 2.0},
    ]


def test_the_dashboard_does_nothing_off_a_terminal(capsys):
    logger = DashboardLogger(total_timesteps=300)
    logger.log({"loss": np.array([1.0])}, steps=np.array([100]))
    logger.log_summary({"Params": 1.0})
    logger.finish()

    assert logger.live is None
    assert capsys.readouterr().out == ""


def test_the_console_prints_one_plain_line_per_interval(capsys):
    logger = ConsoleLogger(total_timesteps=2_000_000, interval=3600)
    logger.log({"monitor/SPS": np.array([0.0])}, steps=np.array([0, 0]))
    logger.log(
        {
            "monitor/SPS": np.array([412_000.0]),
            "training/episode_return": np.array([4.0, 5.0]),
            "training/episode_length": np.array([812.0]),
            "actor/loss": np.array([0.1]),
        },
        steps=np.array([1_000_000]),
    )
    logger.log(
        {"training/episode_return": np.array([9.0])}, steps=np.array([2_000_000])
    )
    printed = capsys.readouterr().out
    logger.finish()

    assert printed == (
        "Step: 1.00M/2.00M  SPS: 412.0K  Episode Return: 4.500  Episode Length: 812.0\n"
    )
    assert capsys.readouterr().out == "Step: 2.00M/2.00M  Episode Return: 9.000\n"


def test_the_console_pads_each_field_to_the_widest_value_it_has_shown(capsys):
    logger = ConsoleLogger(total_timesteps=10_000_000, interval=0)
    for step, value in [(1_000_000, -1.5), (2_000_000, 2.0)]:
        logger.log(
            {
                "training/episode_return": np.array([value]),
                "training/episode_length": np.array([10.0]),
            },
            np.array([step]),
        )

    assert capsys.readouterr().out == (
        "Step: 1.00M/10.00M   Episode Return: -1.500  Episode Length: 10.00\n"
        "Step: 2.00M/10.00M   Episode Return: 2.000   Episode Length: 10.00\n"
    )


def test_the_file_logger_writes_each_video_as_an_mp4_and_nothing_else(tmp_path):
    logger = FileLogger(directory=tmp_path)
    logger.log_artifact(Video("episode", np.zeros((3, 8, 8), np.uint8)), step=100)
    logger.log_artifact(Checkpoint("checkpoint", {}), step=100)

    assert [path.name for path in tmp_path.iterdir()] == ["episode-100.mp4"]


RUN = """
import time
from boonta.loggers import DashboardLogger
logger = DashboardLogger()
print("ready", flush=True)
time.sleep(60)
"""

SHOW_CURSOR = b"\x1b[?25h"


@pytest.mark.parametrize(
    "received, status",
    [(signal.SIGTERM, 128 + signal.SIGTERM), (signal.SIGINT, -signal.SIGINT)],
    ids=["sigterm", "sigint"],
)
def test_a_signal_stops_a_run_using_the_dashboard_and_gives_the_cursor_back(
    received, status
):
    process = subprocess.Popen(
        [sys.executable, "-c", RUN],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "TTY_COMPATIBLE": "1"},
    )
    while b"ready" not in process.stdout.readline():
        assert process.poll() is None, process.stderr.read().decode()
    time.sleep(0.2)

    process.send_signal(received)

    assert process.wait(timeout=10) == status
    assert SHOW_CURSOR in process.stdout.read()


@pytest.mark.parametrize(
    "total_timesteps, bar", [(1000, True), (0, False)], ids=["training", "evaluation"]
)
def test_the_dashboard_draws_a_progress_bar_only_when_it_knows_the_total(
    total_timesteps, bar, monkeypatch
):
    monkeypatch.setenv("TTY_COMPATIBLE", "1")
    from rich.console import Console

    from boonta.loggers.dashboard import THEME

    logger = DashboardLogger(total_timesteps=total_timesteps)
    logger.log({"evaluation/episode_return": np.array([[1.0]])}, steps=np.array([500]))
    console = Console(theme=THEME, width=100, record=True, file=io.StringIO())
    console.print(logger)
    logger.finish()

    assert ("━" in console.export_text()) == bar


def test_the_dashboard_keeps_the_latest_finite_value_of_every_metric(monkeypatch):
    monkeypatch.setenv("TTY_COMPATIBLE", "1")
    logger = DashboardLogger(total_timesteps=1000)
    logger.log(
        {
            "training/episode_return": np.array([3.0, np.nan]),
            "actor/loss": np.array([np.nan]),
        },
        steps=np.array([100]),
    )
    logger.log({"training/episode_return": np.array([np.nan])}, steps=np.array([200]))
    logger.log({"actor/loss": np.array([0.5])}, steps=np.array([300]))
    logger.finish()

    assert logger.metrics == {"training/episode_return": 3.0, "actor/loss": 0.5}


def test_the_wandb_logger_keeps_a_host_copy_of_the_checkpoint_it_will_upload(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))
    monkeypatch.delitem(sys.modules, "boonta.loggers.wandb", raising=False)

    from boonta.loggers.wandb import WandbLogger

    logger = object.__new__(WandbLogger)
    logger.run, logger.checkpoint = None, None
    weights = jnp.arange(4.0)

    logger.log_artifact(Checkpoint("model", {"weights": weights}, 1.0), step=1)
    weights.delete()

    assert logger.checkpoint.data["weights"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_wandb_logger_absorbs_extra_kwargs_and_logs_mixed_summaries(monkeypatch):
    init_calls = []

    class FakeRun:
        def __init__(self):
            self.id = "run-1"
            self.summary = {}
            self.logged = []

        def log(self, data, step=None):
            self.logged.append((step, data))

        def finish(self):
            pass

    fake_run = FakeRun()
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Settings = lambda **kwargs: kwargs
    fake_wandb.Html = lambda content: ("html", content)
    fake_wandb.init = lambda **kwargs: (init_calls.append(kwargs), fake_run)[1]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delitem(sys.modules, "boonta.loggers.wandb", raising=False)

    from boonta.loggers.wandb import WandbLogger

    logger = WandbLogger(
        project="proj", name="run", cfg={"seed": 3}, total_timesteps=1000
    )
    assert "total_timesteps" not in init_calls[0]
    assert init_calls[0]["config"] == {"seed": 3}

    logger.log_summary({"Params": np.array(42), "NaN": np.nan, "Label": "ppo"})
    assert fake_run.summary == {"Params": 42.0, "Label": "ppo"}

    logger.log_artifact(Text("gen", "<bos>a & b<eos>"), step=10)
    assert fake_run.logged == [
        (10, {"gen": ("html", "<pre>&lt;bos&gt;a &amp; b&lt;eos&gt;</pre>")})
    ]


def test_trackio_logger_logs_metrics_summaries_and_artifacts(monkeypatch):
    init_calls = []
    finished_via_module = []

    class FakeArtifact:
        def __init__(self, name, type, metadata=None):
            self.name = name
            self.type = type
            self.metadata = metadata
            self.files = []

        def add_file(self, path):
            self.files.append(Path(path).read_bytes())

    class FakeRun:
        def __init__(self, name, config):
            self.id = "track-1"
            self.name = name
            self.config = dict(config)
            self.logged = []
            self.artifacts = []
            self.finished = False

        def log(self, data, step=None):
            self.logged.append((step, data))

        def log_artifact(self, artifact, aliases=None):
            self.artifacts.append((artifact, aliases))

        def finish(self):
            self.finished = True

    active = [None]

    def fake_init(**kwargs):
        init_calls.append(kwargs)
        run = FakeRun(kwargs.get("name") or "auto-run", kwargs.get("config") or {})
        active[0] = run
        return run

    def fake_finish():
        finished_via_module.append(True)
        active[0].finish()
        active[0] = None

    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = fake_init
    fake_trackio.finish = fake_finish
    fake_trackio.Markdown = lambda content: ("markdown", content)
    fake_trackio.Artifact = FakeArtifact
    fake_trackio.context_vars = types.SimpleNamespace(
        current_run=types.SimpleNamespace(get=lambda: active[0])
    )
    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)
    monkeypatch.delitem(sys.modules, "boonta.loggers.trackio", raising=False)

    from boonta.loggers.trackio import TrackioLogger

    logger = TrackioLogger(
        project="proj",
        name="run",
        cfg={"seed": 7, "_private": "drop-me"},
        space_id="user/space",
        total_timesteps=1000,
    )
    fake_run = logger.run
    assert init_calls == [
        {
            "project": "proj",
            "name": "run",
            "group": None,
            "config": {"seed": 7},
            "resume": "never",
            "embed": False,
            "space_id": "user/space",
        }
    ]

    logger.log_summary(
        {"Params": np.array(128), "NaN": np.nan, "Tag": "ppo", "_skip": 1}
    )
    assert fake_run.config == {"seed": 7, "Params": 128.0, "Tag": "ppo"}

    logger.log({"loss": np.array([1.0, 2.0])}, steps=np.array([0, 100]))
    logger.log_summary({"Final": np.array(9.5), "Note": "ignored-after-log"})
    logger.log_artifact(Metrics("eval", {"score": 3.5}), step=100)
    logger.log_artifact(Text("gen", "hello ```code```"), step=100)

    weights = jnp.arange(4.0)
    logger.log_artifact(Checkpoint("model", {"weights": weights}, 1.5), step=100)
    weights.delete()
    logger.finish()

    assert fake_run.logged == [
        (50, {"loss": 1.0}),
        (100, {"loss": 2.0}),
        (100, {"Final": 9.5}),
        (100, {"score": 3.5}),
        (100, {"gen": ("markdown", "````\nhello ```code```\n````")}),
    ]
    assert len(fake_run.artifacts) == 1
    artifact, aliases = fake_run.artifacts[0]
    assert artifact.name == "model-run"
    assert artifact.metadata == {"score": 1.5}
    assert aliases == ["latest"]
    assert len(artifact.files) == 1
    assert fake_run.finished and finished_via_module == [True]

    monkeypatch.setattr(jax, "process_index", lambda: 1)
    worker = TrackioLogger(project="proj", total_timesteps=1000)
    assert worker.run is None and worker.checkpoint is None


def test_huggingface_logger_uploads_latest_and_best_orbax_checkpoints(
    tmp_path, monkeypatch
):
    import orbax.checkpoint as ocp

    from boonta.loggers import huggingface as hf_logger

    created = []
    uploads = []
    hub_root = tmp_path / "hub"

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def create_repo(self, **kwargs):
            created.append(kwargs)

        def upload_folder(
            self,
            *,
            folder_path,
            repo_id,
            repo_type,
            path_in_repo,
            delete_patterns=None,
            commit_message=None,
        ):
            target = hub_root / path_in_repo
            if delete_patterns == "*" and target.exists():
                shutil.rmtree(target)
            shutil.copytree(folder_path, target, dirs_exist_ok=True)
            steps = sorted(item.name for item in Path(folder_path).iterdir())
            uploads.append((path_in_repo, steps))

    monkeypatch.setattr(hf_logger, "HfApi", FakeHfApi)

    logger = hf_logger.HuggingFaceLogger(
        repo_id="user/checkpoints",
        path_in_repo="ppo_0",
        total_timesteps=1000,
    )
    logger.log_artifact(Metrics("eval", {"return": 1.0}), step=10)
    for step, score in (
        (10, float("-inf")),
        (20, 5.0),
        (30, 2.0),
        (40, float("nan")),
        (50, 8.0),
    ):
        data = {
            "algorithm_state": {
                "w": jnp.full((2,), float(step)),
                "empty": jnp.zeros((0, 2)),
            },
            "step": jnp.int32(step),
        }
        logger.log_artifact(Checkpoint("model", data, score), step=step)
    logger.finish()

    assert created == [
        {
            "repo_id": "user/checkpoints",
            "repo_type": "model",
            "private": False,
            "exist_ok": True,
        }
    ]
    latest_steps = [steps[0] for path, steps in uploads if path == "ppo_0/latest"]
    best_steps = [steps[0] for path, steps in uploads if path == "ppo_0/best"]
    assert latest_steps == ["10", "20", "30", "40", "50"]
    assert best_steps == ["10", "20", "50"]

    best_dir = hub_root / "ppo_0/best/50"
    assert (best_dir / "_METADATA").exists()
    with ocp.StandardCheckpointer() as checkpointer:
        restored = checkpointer.restore(str(best_dir))
    assert int(restored["step"]) == 50
    np.testing.assert_array_equal(
        np.asarray(restored["algorithm_state"]["w"]), np.full((2,), 50.0)
    )


def test_multilogger_finishes_all_loggers_and_dashboard_restores_signals(tmp_path):
    events = []

    class Broken:
        def finish(self):
            events.append("broken")
            raise RuntimeError("network")

    class Healthy:
        def finish(self):
            events.append("healthy")

    with pytest.raises(RuntimeError, match="network"):
        MultiLogger([Broken(), Healthy()]).finish()
    assert events == ["broken", "healthy"]

    before_int = signal.getsignal(signal.SIGINT)
    before_term = signal.getsignal(signal.SIGTERM)
    dashboard = DashboardLogger()
    dashboard.finish()
    assert signal.getsignal(signal.SIGINT) == before_int
    assert signal.getsignal(signal.SIGTERM) == before_term

    empty_file = FileLogger(directory=tmp_path / "empty")
    empty_file.finish()
    assert not (tmp_path / "empty" / "metrics.jsonl").exists()

    nan_file = FileLogger(directory=tmp_path / "nan")
    nan_file.log(
        {"r": np.array([1.0, np.nan, 3.0]), "all_nan": np.array([np.nan])},
        steps=np.array([0, 10]),
    )
    nan_file.finish()
    assert rows(tmp_path / "nan" / "metrics.jsonl") == [
        {"step": 10, "r": 2.0, "all_nan": None}
    ]


def fake_tensorboard(monkeypatch):
    writers = []

    class SummaryWriter:
        def __init__(self, logdir=".", flush_secs=30):
            self.logdir = logdir
            self.flush_secs = flush_secs
            self.scalars = []
            self.texts = []
            self.videos = []
            self.flushed = False
            self.closed = False
            writers.append(self)

        def add_scalar(self, tag, value, global_step=None):
            self.scalars.append((tag, value, global_step))

        def add_text(self, tag, text, global_step=None):
            self.texts.append((tag, text, global_step))

        def add_video(self, tag, video, global_step=None, fps=4):
            self.videos.append((tag, video, global_step, fps))

        def flush(self):
            self.flushed = True

        def close(self):
            self.closed = True

    module = types.ModuleType("tensorboardX")
    module.SummaryWriter = SummaryWriter
    monkeypatch.setitem(sys.modules, "tensorboardX", module)
    monkeypatch.delitem(sys.modules, "boonta.loggers.tensorboard", raising=False)
    return writers


def test_the_tensorboard_logger_writes_scalars_and_skips_non_finite_values(
    tmp_path, monkeypatch
):
    writers = fake_tensorboard(monkeypatch)
    from boonta.loggers import TensorboardLogger

    logger = TensorboardLogger(directory=tmp_path / "tb")
    logger.log(
        {
            "training/episode_return": np.array([1.0, np.nan, 3.0, np.inf]),
            "monitor/SPS": np.array(50.0),
        },
        steps=np.array([0, 100]),
    )
    logger.finish()

    writer, *_ = writers
    assert writer.logdir == str(tmp_path / "tb")
    assert writer.scalars == [
        ("monitor/SPS", 50.0, 100),
        ("training/episode_return", 1.0, 25),
        ("training/episode_return", 3.0, 75),
    ]
    assert writer.flushed and writer.closed


def test_the_tensorboard_logger_handles_summary_config_and_artifacts(
    tmp_path, monkeypatch
):
    writers = fake_tensorboard(monkeypatch)
    from boonta.loggers import TensorboardLogger

    logger = TensorboardLogger(directory=tmp_path / "tb", cfg={"seed": 3})
    logger.log_summary({"Params": 128, "Skipped": np.nan, "Note": "ok"})
    logger.log_artifact(Metrics("trueskill", {"trueskill/rating": 25.0}), step=50)
    logger.log_artifact(Text("generation", "hello"), step=50)
    logger.log_artifact(
        Video("episode", np.zeros((3, 8, 8), np.uint8), fps=12), step=50
    )
    logger.log_artifact(Checkpoint("checkpoint", {}), step=50)
    logger.finish()

    writer, *_ = writers
    assert writer.scalars == [("Params", 128.0, 0), ("trueskill/rating", 25.0, 50)]
    assert [tag for tag, _, _ in writer.texts] == ["config", "Note", "generation"]
    assert '"seed": 3' in writer.texts[0][1]
    assert writer.texts[1] == ("Note", "ok", 0)
    assert writer.texts[2] == ("generation", "hello", 50)
    (tag, video, step, fps), *_ = writer.videos
    assert (tag, video.shape, video.dtype, step, fps) == (
        "episode",
        (1, 3, 3, 8, 8),
        np.uint8,
        50,
        12,
    )


def test_the_tensorboard_logger_does_nothing_on_non_zero_processes(
    tmp_path, monkeypatch
):
    writers = fake_tensorboard(monkeypatch)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    from boonta.loggers import TensorboardLogger

    logger = TensorboardLogger(directory=tmp_path / "tb", cfg={"seed": 0})
    logger.log({"loss": np.array(1.0)}, steps=np.array([0, 10]))
    logger.log_summary({"Params": 10})
    logger.log_artifact(Video("episode", np.zeros((2, 4, 4, 3), np.uint8)), step=10)
    logger.finish()

    assert writers == []


def test_the_tensorboard_logger_config_instantiates_through_hydra(
    tmp_path, monkeypatch
):
    from hydra.utils import instantiate

    writers = fake_tensorboard(monkeypatch)
    cfg = OmegaConf.load(
        Path(__file__).parents[1] / "hangar/config/logger/tensorboard.yaml"
    )
    cfg.directory = str(tmp_path / "tensorboard")

    logger = instantiate(
        cfg,
        cfg={"seed": 0},
        total_timesteps=1000,
        _recursive_=False,
        _convert_="all",
    )
    logger.finish()

    writer, *_ = writers
    assert writer.logdir == str(tmp_path / "tensorboard")
    assert writer.closed
