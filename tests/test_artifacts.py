import dataclasses
import io
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import zoo
from dummies import corridor
from flax import struct
from jax.sharding import PartitionSpec as P
from omegaconf import OmegaConf

from boonta.algorithms.wrappers.population import Population
from boonta.artifacts import Checkpoint, Transcript, Video
from boonta.loggers import FileLogger, OrbaxLogger
from boonta.podracers import anakin
from boonta.utils import (
    get_partition_spec,
    load_checkpoint,
    mesh,
    resolve_checkpoint,
    save_checkpoint,
)
from hangar.debrief import debrief

NUM_ENVS, NUM_STEPS = 8, 4
online = partial(zoo.online, devices=2)


def pair(environment, num_envs, num_steps, podracer):
    algorithm = zoo.ppo(environment, num_envs=num_envs, num_steps=num_steps).algorithm
    return podracer(
        Population(algorithm, count=2),
        zoo.wrap(environment, num_envs),
        num_envs,
        num_steps,
    )


BUILDS = [
    pytest.param(zoo.ppo, id="ppo"),
    pytest.param(zoo.recurrent_ppo, id="recurrent_ppo"),
    pytest.param(pair, id="population"),
]


def build_podracer(build, num_envs=NUM_ENVS):
    return build(corridor(), num_envs=num_envs, num_steps=NUM_STEPS, podracer=online)


def train(podracer):
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3)
    return state


def save(directory, state, **options):
    logger = OrbaxLogger(str(directory / "checkpoints"))
    logs = {"episode_statistics/episode_return": np.ones(4)}
    logger.log_artifact(Checkpoint(**options)(None, None, state, logs), step=96)
    logger.finish()


def assert_restored(saved, loaded):
    assert jax.tree.structure(loaded) == jax.tree.structure(saved)
    for before, after in zip(jax.tree.leaves(saved), jax.tree.leaves(loaded)):
        np.testing.assert_array_equal(np.asarray(after), np.asarray(before))
        assert after.dtype == before.dtype
        assert after.sharding == before.sharding


def moved(before, after):
    return any(
        not np.array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(jax.tree.leaves(before), jax.tree.leaves(after))
    )


@pytest.mark.parametrize("build", BUILDS)
def test_resume_restores_the_whole_algorithm_state(tmp_path, build):
    podracer = build_podracer(build)
    trained = train(podracer)
    fresh = podracer.init(jax.random.key(0))
    save(tmp_path, trained)

    restored = load_checkpoint(tmp_path, fresh)

    assert moved(fresh.algorithm_state.params, trained.algorithm_state.params)
    assert_restored(trained.algorithm_state, restored.algorithm_state)
    steps = int(restored.step)
    resumed, _ = podracer.train(restored, jax.random.key(2), 1)
    assert int(resumed.step) == steps + podracer.batch_size


@pytest.mark.parametrize(
    "fields",
    [("algorithm_state",), ("algorithm_state", "environment_state")],
    ids=["default", "with-environment"],
)
def test_resume_restores_each_saved_field_and_leaves_the_rest_fresh(tmp_path, fields):
    podracer = build_podracer(zoo.ppo)
    trained = train(podracer)
    fresh = podracer.init(jax.random.key(0))
    save(tmp_path, trained, fields=fields)

    restored = load_checkpoint(tmp_path, fresh)

    assert set(load_checkpoint(tmp_path)) == set(fields)
    for field in ("algorithm_state", "environment_state", "timestep"):
        assert moved(getattr(fresh, field), getattr(trained, field))
        expected = trained if field in fields else fresh
        assert_restored(getattr(expected, field), getattr(restored, field))


def test_unified_filter_works_for_both_storing_and_loading(tmp_path):
    podracer = build_podracer(zoo.ppo)
    trained = train(podracer)
    fresh = podracer.init(jax.random.key(0))

    # 1) Filter on store (nested fields + exclude) so unwanted fields are never saved
    store_nested = tmp_path / "nested"
    save(store_nested, trained, fields=("algorithm_state.params", "step"))
    stored_nested = load_checkpoint(store_nested)
    assert set(stored_nested) == {"algorithm_state", "step"}
    assert set(stored_nested["algorithm_state"]) == {"params"}
    restored = load_checkpoint(store_nested, fresh)
    assert_restored(trained.algorithm_state.params, restored.algorithm_state.params)
    assert int(restored.step) == int(trained.step)
    assert_restored(
        fresh.algorithm_state.optimizer_state, restored.algorithm_state.optimizer_state
    )
    assert_restored(fresh.environment_state, restored.environment_state)

    store_excluded = tmp_path / "excluded"
    save(
        store_excluded,
        trained,
        fields=("algorithm_state", "-*optimizer_state", "step"),
    )
    assert set(load_checkpoint(store_excluded)["algorithm_state"]) == {"params"}

    # 2) Store full state, then apply the exact same filter on load (Orbax + msgpack)
    full = tmp_path / "full"
    save(full, trained, fields=("algorithm_state", "environment_state", "step"))

    only_step = load_checkpoint(full, fields=("step",))
    assert set(only_step) == {"step"} and int(only_step["step"]) == int(trained.step)

    by_fields = load_checkpoint(full, fresh, fields=("algorithm_state.params", "step"))
    assert_restored(trained.algorithm_state.params, by_fields.algorithm_state.params)
    assert int(by_fields.step) == int(trained.step)
    assert_restored(
        fresh.algorithm_state.optimizer_state, by_fields.algorithm_state.optimizer_state
    )
    assert_restored(fresh.environment_state, by_fields.environment_state)

    by_exclude = load_checkpoint(
        full, fresh, fields=("-*optimizer_state", "-environment_state")
    )
    assert_restored(trained.algorithm_state.params, by_exclude.algorithm_state.params)
    assert_restored(
        fresh.algorithm_state.optimizer_state,
        by_exclude.algorithm_state.optimizer_state,
    )
    assert_restored(fresh.environment_state, by_exclude.environment_state)

    # 3) Transfer learning: filter down into a single parameter subtree inside params
    layer = next(iter(trained.algorithm_state.params["params"]))
    by_layer = load_checkpoint(
        full, fresh, fields=(f"algorithm_state.params.params.{layer}",)
    )
    assert_restored(
        trained.algorithm_state.params["params"][layer],
        by_layer.algorithm_state.params["params"][layer],
    )
    for other in set(trained.algorithm_state.params["params"]) - {layer}:
        assert_restored(
            fresh.algorithm_state.params["params"][other],
            by_layer.algorithm_state.params["params"][other],
        )

    # 4) Strict validation on load filters (unknown path -> KeyError, extra param -> ValueError)
    with pytest.raises(KeyError):
        load_checkpoint(full, fresh, fields=("algorithm_state.nonexistent",))
    wrong = {**fresh.algorithm_state.params, "extra": jnp.zeros((2,))}
    with pytest.raises(ValueError):
        load_checkpoint(
            full,
            fresh.replace(algorithm_state=fresh.algorithm_state.replace(params=wrong)),
            fields=("algorithm_state.params",),
        )

    # 5) Same filter works identically on msgpack checkpoints
    from flax import serialization

    mp = tmp_path / "full.msgpack"
    mp.write_bytes(
        serialization.to_bytes(
            Checkpoint(fields=("algorithm_state", "environment_state", "step"))(
                None, None, trained, {}
            ).data
        )
    )
    mp_loaded = load_checkpoint(mp, fresh, fields=("algorithm_state.params", "step"))
    assert_restored(trained.algorithm_state.params, mp_loaded.algorithm_state.params)
    assert int(mp_loaded.step) == int(trained.step)
    assert_restored(
        fresh.algorithm_state.optimizer_state, mp_loaded.algorithm_state.optimizer_state
    )
    assert_restored(fresh.environment_state, mp_loaded.environment_state)


def test_resume_fails_when_a_saved_parameter_changed_shape(tmp_path):
    podracer = build_podracer(zoo.recurrent_ppo)
    save(tmp_path, podracer.init(jax.random.key(0)))
    fresh = podracer.init(jax.random.key(0))
    wrong = jax.tree.map(
        lambda leaf: (
            jnp.zeros((leaf.shape[0] + 1, *leaf.shape[1:]), leaf.dtype)
            if leaf.ndim
            else leaf
        ),
        fresh.algorithm_state.params,
    )

    with pytest.raises(ValueError, match="stored shape"):
        load_checkpoint(
            tmp_path,
            fresh.replace(algorithm_state=fresh.algorithm_state.replace(params=wrong)),
        )


def test_resume_fails_when_a_saved_parameter_structure_differs(tmp_path):
    podracer = build_podracer(zoo.ppo)
    save(tmp_path, podracer.init(jax.random.key(0)))
    fresh = podracer.init(jax.random.key(0))
    wrong = {**fresh.algorithm_state.params, "extra": jnp.zeros((2,))}

    with pytest.raises(ValueError):
        load_checkpoint(
            tmp_path,
            fresh.replace(algorithm_state=fresh.algorithm_state.replace(params=wrong)),
        )


@struct.dataclass
class Holding:
    algorithm_state: tuple


def test_a_checkpoint_keeps_empty_arrays_in_place(tmp_path):
    saved = Holding(
        (jnp.arange(3.0), jnp.zeros((0, 4), jnp.int32), {"pool": jnp.ones((5, 0))})
    )
    save(tmp_path, saved)

    fresh = Holding(
        (jnp.zeros(3), jnp.ones((0, 4), jnp.int32), {"pool": jnp.zeros((5, 0))})
    )
    restored = load_checkpoint(tmp_path, fresh)

    assert_restored(saved.algorithm_state, restored.algorithm_state)


def test_a_recurrent_checkpoint_holds_no_carry_and_loads_into_a_different_env_count(
    tmp_path,
):
    saved = build_podracer(zoo.recurrent_ppo)
    wider = build_podracer(zoo.recurrent_ppo, num_envs=2 * NUM_ENVS)
    trained = train(saved)
    save(tmp_path, trained)

    raw = load_checkpoint(tmp_path)
    loaded = load_checkpoint(tmp_path, wider.init(jax.random.key(0)))

    assert "carry" not in raw and "carry" not in raw["algorithm_state"]
    assert_restored(trained.algorithm_state.params, loaded.algorithm_state.params)
    assert int(loaded.step) == int(trained.step)
    assert loaded.carry.shape[0] == 2 * NUM_ENVS


def test_msgpack_checkpoint_restores_partial_fields_onto_target_sharding(tmp_path):
    from flax import serialization

    podracer = build_podracer(zoo.ppo)
    trained = train(podracer)
    fresh = podracer.init(jax.random.key(0))
    artifact = Checkpoint()(None, None, trained, {})
    path = tmp_path / "model.msgpack"
    path.write_bytes(serialization.to_bytes(artifact.data))

    restored = load_checkpoint(path, fresh)

    assert_restored(trained.algorithm_state, restored.algorithm_state)
    assert int(restored.step) == int(trained.step)
    assert_restored(fresh.environment_state, restored.environment_state)


def test_save_and_load_checkpoint_roundtrips_with_hf_uri(tmp_path, monkeypatch):
    import sys
    import types

    hub = tmp_path / "hub"
    save_checkpoint(
        hub / "ppo_0/latest/10",
        {"algorithm_state": {"w": jnp.arange(3.0)}, "step": jnp.int32(10)},
    )
    save_checkpoint(
        hub / "ppo_0/best/5",
        {"algorithm_state": {"w": jnp.full((3,), 9.0)}, "step": jnp.int32(5)},
    )

    calls = []

    def fake_snapshot_download(repo_id, *, repo_type="model", allow_patterns=None):
        calls.append((repo_id, repo_type, allow_patterns))
        return str(hub)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    latest = load_checkpoint("hf://user/checkpoints/ppo_0")
    best = load_checkpoint("hf://user/checkpoints/ppo_0/best")

    assert int(latest["step"]) == 10
    assert int(best["step"]) == 5
    np.testing.assert_array_equal(
        np.asarray(best["algorithm_state"]["w"]), np.full((3,), 9.0)
    )
    assert calls[0] == ("user/checkpoints", "model", ["ppo_0/**", "ppo_0"])
    assert calls[1] == ("user/checkpoints", "model", ["ppo_0/best/**", "ppo_0/best"])


def test_a_host_and_path_is_recognised_as_a_remote_checkpoint_and_a_local_path_is_not(
    tmp_path,
):
    from boonta.utils.checkpoint import remote_parts

    assert remote_parts("ias:/path/to/checkpoint") == ("ias", "/path/to/checkpoint")
    assert remote_parts("me@host:~/runs/a") == ("me@host", "~/runs/a")
    assert remote_parts(str(tmp_path)) is None
    assert remote_parts("C:\\runs") is None
    assert remote_parts("https://example.org/a") is None
    assert remote_parts("a/b:c") is None


def test_a_remote_run_directory_is_pulled_once_to_the_cache_at_its_latest_checkpoint(
    tmp_path, monkeypatch
):
    import shutil
    import subprocess

    remote = tmp_path / "remote" / "run"
    for step in (1, 12, 3):
        (remote / "checkpoints/latest" / str(step) / "algorithm_state").mkdir(
            parents=True
        )
        (remote / "checkpoints/latest" / str(step) / "algorithm_state/data").write_text(
            str(step)
        )
    calls = []

    def fake(command, **kwargs):
        calls.append(command[0])
        if command[0] == "ssh":
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=str(remote / "checkpoints/latest/12") + "\n",
                stderr="",
            )
        shutil.copytree(
            remote / "checkpoints/latest/12", command[-1], dirs_exist_ok=True
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setenv("BOONTA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(subprocess, "run", fake)

    first = resolve_checkpoint(f"cluster:{remote}")
    second = resolve_checkpoint(f"cluster:{remote}")

    assert first == second
    assert first.endswith("checkpoints/latest/12")
    assert (Path(first) / "algorithm_state/data").read_text() == "12"
    assert str(tmp_path / "cache") in first
    assert len([call for call in calls if call != "ssh"]) == 1


def test_resolve_checkpoint_finds_the_latest_checkpoint_of_a_run_directory(tmp_path):
    log_scores(tmp_path / "checkpoints", [1.0, 3.0, 2.0])

    assert resolve_checkpoint(tmp_path) == str(tmp_path / "checkpoints/latest/3")
    assert resolve_checkpoint(tmp_path / "checkpoints") == str(
        tmp_path / "checkpoints/latest/3"
    )
    assert resolve_checkpoint(tmp_path / "checkpoints/best") == str(
        tmp_path / "checkpoints/best/2"
    )
    assert resolve_checkpoint(tmp_path / "checkpoints/best/2") == str(
        tmp_path / "checkpoints/best/2"
    )
    assert resolve_checkpoint(None) is None


def test_the_checkpointer_saves_exactly_the_fields_it_names():
    state = SimpleNamespace(algorithm_state="learned", environment_state="played")

    default = Checkpoint()(None, None, state, {})
    both = Checkpoint(fields=["algorithm_state", "environment_state"])(
        None, None, state, {}
    )

    assert default.data == {"algorithm_state": "learned"}
    assert both.data == {"algorithm_state": "learned", "environment_state": "played"}


def test_the_checkpointer_scores_by_mean_episode_return_unless_told_otherwise():
    state = SimpleNamespace(algorithm_state="learned")
    logs = {
        "episode_statistics/episode_return": np.array([1.0, np.nan, 5.0]),
        "bonus": [7.0],
    }

    assert Checkpoint()(None, None, state, logs).score == 3.0
    assert (
        Checkpoint(score=lambda logs: logs["bonus"])(None, None, state, logs).score
        == 7.0
    )
    assert Checkpoint()(None, None, state, {}).score == float("-inf")
    assert Checkpoint()(None, None, state, {"loss": [1.0]}).score == float("-inf")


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

    metrics = np.load(tmp_path / "metrics.npz")
    np.testing.assert_array_equal(metrics["steps"], [0, 100, 200])
    np.testing.assert_array_equal(metrics["monitor/SPS"].ravel(), [0.0, 5.0, np.nan])
    np.testing.assert_array_equal(
        metrics["training/episode_return"].ravel(), [np.nan, 2.0, 4.0]
    )


def test_the_file_logger_writes_each_video_as_an_mp4_and_nothing_else(tmp_path):
    logger = FileLogger(directory=tmp_path)
    logger.log_artifact(Video("episode", np.zeros((3, 8, 8), np.uint8)), step=100)
    logger.log_artifact(Checkpoint("checkpoint", {}), step=100)

    assert [path.name for path in tmp_path.iterdir()] == ["episode-100.mp4"]


@struct.dataclass
class Count:
    step: jax.Array


def race(step, environment):
    algorithm = SimpleNamespace(
        step=step, init=lambda key, timestep: (Count(jnp.array(0)), None)
    )
    jax.set_mesh(mesh(1))
    podracer = anakin.Anakin(algorithm, environment, rollout_length=1)
    return podracer, podracer.init(jax.random.key(1))


def test_the_render_artifact_plays_and_draws_the_first_environment():
    from boonta.environments import gymnax

    environment = zoo.wrap(gymnax.make("Breakout-MinAtar"), NUM_ENVS)
    environment.time_limit = lambda: 15
    space = environment.action_space()
    num_actions = space.num_actions

    def step(state, carry, key, timestep, temperature=1.0):
        action = jax.random.randint(key, (NUM_ENVS,), 0, num_actions, space.dtype)
        return state, carry, action, {}

    podracer, state = race(step, environment)
    video = Video()(jax.random.key(0), podracer, state, {})

    frames, _, _, channels = video.data.shape
    assert 1 < frames <= 16 and channels == 3
    assert len(np.unique(video.data.reshape(frames, -1), axis=0)) > 1


def test_the_render_artifact_stops_when_the_first_episode_ends():
    environment = zoo.wrap(corridor(), NUM_ENVS)
    environment.time_limit = lambda: 12
    environment.render = lambda state: np.zeros((1, 1, 3))

    def step(state, carry, key, timestep, temperature=1.0):
        return state, carry, timestep.obs.argmax(-1) % 2, {}

    podracer, state = race(step, environment)
    video = Video()(jax.random.key(0), podracer, state, {})

    frames, *_ = video.data.shape
    assert frames == corridor().shortest


def test_the_transcript_artifact_plays_its_own_episode_and_decodes_each_environment(
    monkeypatch,
):
    class Tokenizer:
        def decode(self, tokens):
            return " ".join(map(str, tokens))

    monkeypatch.setattr(
        "boonta.artifacts.transcript.load_tokenizer", lambda repo_id: Tokenizer()
    )
    environment = zoo.wrap(corridor(), NUM_ENVS)
    environment.time_limit = lambda: 3

    def step(state, carry, key, timestep, temperature=1.0):
        return state, carry, jnp.arange(NUM_ENVS, dtype=jnp.int32) % 2, {}

    podracer, state = race(step, environment)
    text = Transcript("repo", num_examples=3)(jax.random.key(0), podracer, state, {})

    assert text.data == "0: 0 0 0 0\n\n1: 1 1 1 1\n\n2: 0 0 0 0"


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
        [sys.executable, "-c", RUN], stdout=subprocess.PIPE, stderr=subprocess.PIPE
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
    total_timesteps, bar
):
    from rich.console import Console

    from boonta.loggers import DashboardLogger
    from boonta.loggers.dashboard import THEME

    logger = DashboardLogger(total_timesteps=total_timesteps)
    logger.log({"evaluation/episode_return": np.array([[1.0]])}, steps=np.array([500]))
    console = Console(theme=THEME, width=100, record=True, file=io.StringIO())
    console.print(logger)
    logger.finish()

    assert ("━" in console.export_text()) == bar


class Layout:
    def __init__(self, array):
        self.array = array

    def __hash__(self):
        return hash(self.array.tobytes())

    def __eq__(self, other):
        return np.array_equal(self.array, other.array)


@dataclasses.dataclass
class Packed:
    values: jax.Array
    layout: np.ndarray


jax.tree_util.register_pytree_with_keys(
    Packed,
    lambda node: (
        ((jax.tree_util.GetAttrKey("values"), node.values),),
        Layout(node.layout) if isinstance(node.layout, np.ndarray) else node.layout,
    ),
    lambda layout, values: Packed(values=values[0], layout=layout.array),
)


def test_get_partition_spec_keeps_fields_that_are_not_pytree_children():
    node = Packed(values=jnp.zeros((4, 2)), layout=np.arange(3))

    specs = get_partition_spec(node, P("data"))
    roundtrip = jax.tree.map(lambda spec: spec, specs)

    assert roundtrip.values == P("data")
    np.testing.assert_array_equal(roundtrip.layout, np.arange(3))


@struct.dataclass
class Weights:
    kernel: jax.Array


@struct.dataclass
class Seat:
    carry: jax.Array = struct.field(metadata={"partition_spec": P("data")})
    opponents: jax.Array = struct.field(metadata={"partition_spec": P()})
    weights: Weights
    step: jax.Array


@pytest.mark.parametrize("root", [P(), P("data")], ids=["replicated", "sharded"])
def test_get_partition_spec_follows_a_fields_spec_and_inherits_its_parents_otherwise(
    root,
):
    seat = Seat(
        carry=jnp.zeros((4, 2)),
        opponents=jnp.zeros((3, 2)),
        weights=Weights(kernel=jnp.zeros((2, 2))),
        step=jnp.array(0),
    )

    specs = get_partition_spec(seat, root)

    assert specs.carry == P("data")
    assert specs.opponents == P()
    assert specs.weights.kernel == root
    assert specs.step == P()


TRAINED_WITH = [
    "algorithm=ippo",
    "environment=dune_sea/oasis",
    "environment.kwargs.num_agents=8",
    "logger=[dashboard,orbax]",
    "artifact=checkpoint",
    "seed=3",
    "num_steps=1_000",
    "hydra/launcher=submitit",
    "curriculum=plr",
    "curriculum.replay_probability=0.8",
]


def evaluation_command(capsys, run_dir, overrides):
    (run_dir / "checkpoints").mkdir(parents=True)
    debrief(run_dir, overrides)
    *_, command = capsys.readouterr().out.strip().split("\n\n")
    return " ".join(part.strip() for part in command.split("\\\n"))


def test_the_evaluation_command_keeps_what_shapes_the_model_and_drops_what_only_trains(
    capsys, tmp_path
):
    command = evaluation_command(capsys, tmp_path, TRAINED_WITH)

    assert command == (
        f"boonta evaluate checkpoint={tmp_path} algorithm=ippo "
        "environment=dune_sea/oasis environment.kwargs.num_agents=8"
    )


def test_the_evaluation_command_quotes_what_the_shell_would_expand(capsys, tmp_path):
    command = evaluation_command(
        capsys, tmp_path / "with space", ["network.sizes=[1,2]"]
    )

    assert (
        command
        == f"boonta evaluate 'checkpoint={tmp_path}/with space' 'network.sizes=[1,2]'"
    )


def test_debrief_prints_only_the_evaluation_command(capsys, tmp_path):
    (tmp_path / "checkpoints").mkdir()

    debrief(tmp_path, TRAINED_WITH)

    printed = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert printed[0] == "Evaluate this run with:"
    assert [line.strip(" \\") for line in printed[1:4]] == [
        "boonta evaluate",
        f"checkpoint={tmp_path}",
        "algorithm=ippo",
    ]


def test_debrief_prints_nothing_without_a_checkpoint(capsys, tmp_path):
    debrief(tmp_path, TRAINED_WITH)

    assert capsys.readouterr().out == ""


def test_the_wandb_logger_keeps_a_host_copy_of_the_checkpoint_it_will_upload(
    monkeypatch,
):
    import sys
    import types

    import jax.numpy as jnp

    monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))
    monkeypatch.delitem(sys.modules, "boonta.loggers.wandb", raising=False)

    from boonta.artifacts import Checkpoint
    from boonta.loggers.wandb import WandbLogger

    logger = object.__new__(WandbLogger)
    logger.run, logger.checkpoint = None, None
    weights = jnp.arange(4.0)

    logger.log_artifact(Checkpoint("model", {"weights": weights}, 1.0), step=1)
    weights.delete()

    assert logger.checkpoint.data["weights"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_wandb_logger_absorbs_extra_kwargs_and_logs_mixed_summaries(monkeypatch):
    import sys
    import types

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

    from boonta.artifacts import Text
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
    import sys
    import types

    from boonta.artifacts import Checkpoint, Metrics, Text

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
    import shutil

    import orbax.checkpoint as ocp

    from boonta.artifacts import Checkpoint, Metrics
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
    from boonta.loggers import DashboardLogger, FileLogger, MultiLogger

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
    assert not (tmp_path / "empty" / "metrics.npz").exists()

    nan_file = FileLogger(directory=tmp_path / "nan")
    nan_file.log(
        {"r": np.array([1.0, np.nan, 3.0]), "all_nan": np.array([np.nan])},
        steps=np.array([0, 10]),
    )
    nan_file.finish()
    loaded = np.load(tmp_path / "nan" / "metrics.npz")
    assert loaded["r"].item() == 2.0 and np.isnan(loaded["all_nan"].item())


def fake_tensorboard(monkeypatch):
    import types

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
    from boonta.artifacts import Metrics, Text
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


def test_an_artifact_seed_can_be_built_from_a_step_count_beyond_32_bits():
    import jax

    key = jax.random.key(0)
    step = 4_303_355_904

    folded = jax.random.fold_in(key, step & 0xFFFFFFFF)

    assert folded.shape == key.shape


def test_the_system_monitor_counts_the_steps_taken_since_it_last_reported(monkeypatch):
    from hangar import system_monitor

    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(system_monitor.time, "monotonic", lambda: next(clock))
    monitor = system_monitor.SystemMonitor()

    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 50.0
    assert monitor.metrics(num_steps=1000)["monitor/SPS"].item() == 100.0


def test_the_system_monitor_leaves_compilation_out_of_the_steps_per_second(monkeypatch):
    from hangar import system_monitor

    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(system_monitor.time, "monotonic", lambda: next(clock))
    monitor = system_monitor.SystemMonitor()
    monitor.record_compilation("/jax/core/compile/backend_compile_duration", 5.0)

    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 100.0
    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 50.0
