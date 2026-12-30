import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.utils import JobStatus
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.utils import load_checkpoint
from hangar import recipes  # noqa: F401
from hydra_plugins.hydra_pbt_sweeper._population import choose, perturb, sample, typed

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "hangar/config"
APP = Path(__file__).parent / "sweeper"


def missing(module):
    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:
        return True


CARBS = pytest.mark.skipif(missing("carbs"), reason="needs carbs")
SUBMITIT = pytest.mark.skipif(
    missing("hydra_plugins.hydra_submitit_launcher"),
    reason="needs hydra-submitit-launcher",
)

SPACE = {
    "lr": {"distribution": "log_normal", "min": 1e-4, "max": 1e-2},
    "clip": {"distribution": "uniform", "min": 0.1, "max": 0.3},
    "epochs": {"distribution": "int_uniform", "min": 1, "max": 8},
    "minibatches": {"distribution": "uniform_pow2", "min": 1, "max": 32},
    "lambda": {"distribution": "logit_normal", "min": 0.8, "max": 0.99},
}


def params():
    return {name: typed(entry) for name, entry in SPACE.items()}


class Launcher:
    def __init__(self, score):
        self.score = score
        self.batches = []

    def launch(self, overrides, initial_job_idx):
        self.batches.append(
            [dict(item.split("=", 1) for item in override) for override in overrides]
        )
        return [
            SimpleNamespace(
                status=JobStatus.COMPLETED,
                return_value={"score": self.score(job), "cost": 1.0},
            )
            for job in self.batches[-1]
        ]


def population(tmp_path, score, **settings):
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        cfg = compose(
            "train",
            overrides=[
                "hydra/sweeper=pbt",
                f"hydra.sweep.dir={tmp_path}",
                "num_steps=1200",
            ],
            return_hydra_config=True,
        )
    for name, value in settings.items():
        cfg.hydra.sweeper[name] = value
    built = instantiate(cfg.hydra.sweeper).population
    built.config = cfg
    built.launcher = Launcher(score)
    built.validate_batch_is_legal = lambda batch: None
    return built


def test_samples_stay_inside_the_space():
    rng = np.random.default_rng(0)
    space = params()
    for _ in range(200):
        drawn = {name: sample(entry, rng) for name, entry in space.items()}
        for name, entry in space.items():
            assert entry.min <= drawn[name] <= entry.max
        assert isinstance(drawn["epochs"], int)
        assert drawn["minibatches"] in (1, 2, 4, 8, 16, 32)


def test_perturbation_scales_by_a_factor_and_clips_to_the_bounds():
    rng = np.random.default_rng(0)
    space = params()
    values = {"lr": 1e-3, "clip": 0.29, "epochs": 4, "minibatches": 8, "lambda": 0.95}
    for _ in range(50):
        moved = perturb(values, space, rng, [0.8, 1.25], 0.0)
        assert moved["lr"] in (pytest.approx(8e-4), pytest.approx(1.25e-3))
        assert moved["clip"] in (pytest.approx(0.232), 0.3)
        assert moved["epochs"] in (3, 5)
        assert moved["lambda"] in (0.8, 0.99)


def test_categoricals_shift_to_a_neighbour_and_stop_at_the_ends():
    rng = np.random.default_rng(0)
    space = {"minibatches": params()["minibatches"]}
    shifted = {
        perturb({"minibatches": 8}, space, rng, [0.8, 1.25], 0.0)["minibatches"]
        for _ in range(100)
    }
    lowest = {
        perturb({"minibatches": 1}, space, rng, [0.8, 1.25], 0.0)["minibatches"]
        for _ in range(100)
    }
    highest = {
        perturb({"minibatches": 32}, space, rng, [0.8, 1.25], 0.0)["minibatches"]
        for _ in range(100)
    }
    assert shifted == {4, 16}
    assert lowest == {1, 2}
    assert highest == {16, 32}


@pytest.mark.parametrize("probability", [0.0, 0.25, 1.0])
def test_every_parameter_resamples_with_the_resample_probability(probability):
    rng = np.random.default_rng(0)
    space = params()
    values = {"lr": 1e-3, "clip": 0.2, "epochs": 4, "minibatches": 8, "lambda": 0.9}
    neighbours = {
        "lr": [8e-4, 1.25e-3],
        "clip": [0.16, 0.25],
        "epochs": [3, 5],
        "minibatches": [4, 16],
        "lambda": [0.8, 0.99],
    }
    trials = 4000
    resampled = {name: 0 for name in values}
    for _ in range(trials):
        moved = perturb(values, space, rng, [0.8, 1.25], probability)
        for name, value in moved.items():
            resampled[name] += not np.isclose(value, neighbours[name]).any()
    for name in ("lr", "clip", "lambda"):
        assert resampled[name] / trials == pytest.approx(probability, abs=0.04), name
    for name in ("epochs", "minibatches"):
        assert (resampled[name] > 0) == (probability > 0), name


def test_the_bottom_fraction_copies_a_significantly_better_member():
    fitness = np.array([[1.0, 1.1], [5.0, 5.1], [9.0, 9.1], [3.0, 3.1]])
    sources = choose(fitness, np.random.default_rng(0), fraction=0.25, threshold=2.0)
    np.testing.assert_array_equal(sources, [2, 1, 2, 3])


@pytest.mark.parametrize(
    "members, fraction, count",
    [
        (4, 0.25, 1),
        (10, 0.25, 3),
        (5, 0.2, 1),
        (8, 0.5, 4),
        (3, 0.5, 1),
        (2, 0.25, 1),
        (1, 0.25, 0),
    ],
)
def test_the_quantile_holds_the_ceiling_of_the_fraction_and_at_most_half(
    members, fraction, count
):
    fitness = np.arange(members, dtype=np.float64).reshape(members, 1) * 100
    copied = set()
    for seed in range(50):
        sources = choose(
            fitness, np.random.default_rng(seed), fraction=fraction, threshold=0.0
        )
        losers = {member for member, source in enumerate(sources) if source != member}
        assert losers == set(range(count))
        assert all(source >= members - count for source in sources[:count])
        copied |= set(sources[:count].tolist())
    assert copied == set(range(members - count, members))


def test_a_gap_inside_the_noise_copies_nothing():
    fitness = np.array([[0.0, 10.0], [5.0, 5.0], [6.0, 14.0], [4.0, 6.0]])
    sources = choose(fitness, np.random.default_rng(0), fraction=0.25, threshold=2.0)
    np.testing.assert_array_equal(sources, [0, 1, 2, 3])


def test_a_member_without_a_score_always_copies():
    fitness = np.array([[-np.inf], [1.0], [2.0], [1.5]])
    sources = choose(fitness, np.random.default_rng(0), fraction=0.25, threshold=1e9)
    np.testing.assert_array_equal(sources, [2, 1, 2, 3])


def test_generations_must_divide_the_budget(tmp_path):
    built = population(tmp_path, lambda job: 0.0, generations=7)
    with pytest.raises(ValueError, match=r"must divide \{'num_steps': 1200\}"):
        built.sweep([])
    assert built.launcher.batches == []


def test_each_generation_resumes_from_the_one_before(tmp_path):
    built = population(
        tmp_path,
        lambda job: float(job["recipe.learning_rate"]) * 1000,
        members=4,
        seeds=2,
        generations=3,
    )
    results = built.sweep(["algorithm=ppo", "num_steps=5"])

    batches = built.launcher.batches
    assert len(batches) == 3
    for generation, batch in enumerate(batches):
        assert len(batch) == 8
        for index, job in enumerate(batch):
            member, seed = divmod(index, 2)
            assert job["algorithm"] == "ppo"
            assert job["num_steps"] == str(400 * (generation + 1))
            assert job["scoring"] == "final"
            assert (
                job["hydra.sweep.subdir"]
                == f"generation_{generation}/member_{member}/seed_{seed}"
            )
            assert job["+artifact@artifacts.checkpoint"] == "checkpoint"
            assert job["+logger@loggers.orbax"] == "orbax"
            assert job["++loggers.orbax.max_to_keep"] == "1"
            assert job["++loggers.orbax.best"] == "false"
            if generation == 0:
                assert "checkpoint" not in job
            else:
                assert job["checkpoint"].endswith(f"seed_{seed}")
                assert f"generation_{generation - 1}/" in job["checkpoint"]

    with open(tmp_path / "population.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert {
        "generation",
        "member",
        "parent",
        "score",
        "score_0",
        "score_1",
        "recipe.learning_rate",
    } <= set(rows[0])
    assert len(results["schedule"]) == 3
    assert results["best_value"] == max(
        float(row["score"]) for row in rows if row["generation"] == "2"
    )


def test_a_copy_loads_the_winners_checkpoint_and_perturbs_its_parameters(tmp_path):
    built = population(
        tmp_path,
        lambda job: float(job["recipe.learning_rate"]) * 1000,
        members=4,
        seeds=1,
        generations=2,
        threshold=0.0,
        resample_probability=0.0,
    )
    built.sweep([])
    first, second = built.launcher.batches
    scores = [float(job["recipe.learning_rate"]) for job in first]
    best, worst = int(np.argmax(scores)), int(np.argmin(scores))
    assert second[worst]["checkpoint"].endswith(f"generation_0/member_{best}/seed_0")
    assert float(second[worst]["recipe.learning_rate"]) / scores[best] in (
        pytest.approx(0.8),
        pytest.approx(1.25),
    )
    for member in set(range(4)) - {worst}:
        assert second[member]["checkpoint"].endswith(
            f"generation_0/member_{member}/seed_0"
        )
        assert (
            second[member]["recipe.learning_rate"]
            == first[member]["recipe.learning_rate"]
        )


@pytest.mark.slow
def test_pbt_trains_ppo_and_resumes_each_member(tmp_path):
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "hangar/train.py"),
            "-m",
            "hydra/sweeper=pbt",
            "algorithm=ppo",
            "environment=gymnax/minatar/breakout",
            "logger=file",
            "environment.num_envs=8",
            "podracer.rollout_length=4",
            "algorithm.num_minibatches=1",
            "num_artifacts=2",
            "num_steps=128",
            "hydra.sweeper.members=2",
            "hydra.sweeper.seeds=1",
            "hydra.sweeper.generations=2",
            "++hydra.sweeper.params={"
            "recipe.learning_rate:{distribution:log_normal,min:2.5e-5,max:2.5e-3},"
            "algorithm.entropy_coefficient:{distribution:log_normal,min:1e-4,max:0.1}"
            "}",
            f"hydra.sweep.dir={tmp_path}",
        ],
        check=True,
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": path, "JAX_PLATFORMS": "cpu"},
    )
    for member in range(2):
        runs = [
            tmp_path / f"generation_{generation}/member_{member}/seed_0"
            for generation in range(2)
        ]
        first, second = (load_checkpoint(run) for run in runs)
        assert int(first["step"]) == 64
        assert int(second["step"]) == 128
        for run, step in zip(runs, (64, 128)):
            assert [item.name for item in (run / "checkpoints").iterdir()] == ["latest"]
            assert [item.name for item in (run / "checkpoints/latest").iterdir()] == [
                str(step)
            ]
            last = (run / "metrics.jsonl").read_text().splitlines()[-1]
            assert json.loads(last)["step"] == step
    results = OmegaConf.load(tmp_path / "optimization_results.yaml")
    assert set(results.best_params) == {
        "recipe.learning_rate",
        "algorithm.entropy_coefficient",
    }


def carbs_entry(distribution, low, high, **kwargs):
    from hydra_plugins.hydra_carbs_sweeper.config import ParamConfig

    return ParamConfig(distribution=distribution, min=low, max=high, **kwargs)


def carbs_search(config_name="sphere", overrides=()):
    with initialize_config_dir(config_dir=str(APP / "conf"), version_base=None):
        cfg = compose(config_name, overrides=list(overrides), return_hydra_config=True)
        return instantiate(cfg.hydra.sweeper).search


@CARBS
def test_center_is_geometric_for_log_spaces():
    from hydra_plugins.hydra_carbs_sweeper._spaces import center
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    assert center(carbs_entry(Distribution.log_normal, 1e-4, 1e-2)) == 1e-3
    assert center(carbs_entry(Distribution.uniform, 0.0, 1.0)) == 0.5


@CARBS
def test_explicit_center_wins():
    from hydra_plugins.hydra_carbs_sweeper._spaces import center
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    assert center(carbs_entry(Distribution.uniform, 0.0, 1.0, center=0.25)) == 0.25
    assert center(carbs_entry(Distribution.uniform, 0.0, 1.0, center=2.0)) == 1.0
    assert math.isclose(center(carbs_entry(Distribution.logit_normal, 0.1, 0.9)), 0.5)


@CARBS
@pytest.mark.parametrize(
    "distribution_name, low, high",
    [
        ("uniform", 0.05, 0.5),
        ("uniform_pow2", 64, 4096),
        ("log_normal", 1e-5, 1e-2),
        ("logit_normal", 0.9, 0.999),
    ],
)
def test_a_default_scale_spans_the_range_in_four_units(distribution_name, low, high):
    from hydra_plugins.hydra_carbs_sweeper._spaces import space
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    built = space(carbs_entry(Distribution[distribution_name], low, high))
    assert math.isclose(
        built.basic_from_param(high) - built.basic_from_param(low), 4.0, rel_tol=1e-6
    )


@CARBS
def test_an_integer_space_can_reach_its_neighbours():
    from hydra_plugins.hydra_carbs_sweeper._spaces import space
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    assert space(carbs_entry(Distribution.int_uniform, 1, 4)).scale >= 3.0


@CARBS
@pytest.mark.parametrize(
    "distribution_name, low, high, value",
    [
        ("uniform", -1.0, 1.0, 0.25),
        ("log_normal", 1e-4, 1e-1, 1e-3),
        ("logit_normal", 0.01, 0.99, 0.4),
    ],
)
def test_round_trip_through_basic(distribution_name, low, high, value):
    from hydra_plugins.hydra_carbs_sweeper._spaces import space
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    built = space(carbs_entry(Distribution[distribution_name], low, high))
    assert math.isclose(
        built.param_from_basic(built.basic_from_param(value)), value, rel_tol=1e-6
    )


@CARBS
def test_pow2_snaps_to_powers_of_two():
    from hydra_plugins.hydra_carbs_sweeper._spaces import space
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    built = space(carbs_entry(Distribution.uniform_pow2, 32, 1024))
    assert built.param_from_basic(built.basic_from_param(256)) == 256


@CARBS
def test_plain_dict_entries_get_param_defaults():
    from hydra_plugins.hydra_carbs_sweeper._search import typed as carbs_typed
    from hydra_plugins.hydra_carbs_sweeper._spaces import center, space
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    plain = carbs_typed({"distribution": "int_uniform", "min": 1, "max": 8})
    assert plain.distribution == Distribution.int_uniform
    assert (plain.center, plain.scale, plain.rounding_factor) == (None, None, 1)
    assert center(plain) == 4.5
    assert space(plain).is_integer


@CARBS
def test_a_top_level_search_space_is_the_default(tmp_path):
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    params = carbs_search().params
    assert set(params) == {"x", "y"}
    assert params["x"].distribution == Distribution.uniform
    assert params["x"].rounding_factor == 1
    assert params["y"].center == 0.5
    carbs_search().build(tmp_path)


@CARBS
def test_without_a_search_space_there_is_nothing_to_sweep():
    assert carbs_search("bare").params == {}


@CARBS
def test_explicit_params_win():
    from hydra_plugins.hydra_carbs_sweeper.config import Distribution

    params = carbs_search("explicit").params
    assert set(params) == {"x", "y"}
    assert params["y"].distribution == Distribution.uniform
    assert (params["y"].min, params["y"].max) == (0.0, 1.0)
    replaced = carbs_search(
        overrides=["++hydra.sweeper.params={y:{distribution:uniform,min:0,max:1}}"]
    )
    assert set(replaced.params) == {"y"}


@CARBS
@pytest.mark.slow
def test_sweeps_the_search_space_end_to_end(tmp_path):
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [
            sys.executable,
            str(APP / "app.py"),
            "-m",
            "hydra.sweeper.n_trials=6",
            "hydra.sweeper.num_random_samples=2",
            "hydra.sweeper.resample_frequency=2",
            f"hydra.sweep.dir={tmp_path}",
        ],
        check=True,
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": path},
    )
    results = OmegaConf.load(tmp_path / "optimization_results.yaml")
    assert set(results.best_params) >= {"x", "y"}
    assert len(list(tmp_path.glob("[0-9]*"))) == 6
    assert [trial.trial for trial in results.trials] == list(range(6))
    assert set(results.trials[0]) == {"trial", "score", "cost", "x", "y"}
    resampled = results.best_resampled
    assert len(resampled.trials) == len(resampled.scores) >= 2
    assert resampled.value == sum(resampled.scores) / len(resampled.scores)
    assert {
        tuple(results.trials[trial][name] for name in ("x", "y"))
        for trial in resampled.trials
    } == {(resampled.params.x, resampled.params.y)}


def sweep(tmp_path, *overrides):
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    return subprocess.run(
        [
            sys.executable,
            str(APP / "app.py"),
            "-m",
            "hydra.sweeper.num_random_samples=2",
            f"hydra.sweep.dir={tmp_path}",
            *overrides,
        ],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": path},
        capture_output=True,
        text=True,
    )


@CARBS
@pytest.mark.slow
def test_trials_in_flight_together_need_their_own_processes(tmp_path):
    run = sweep(tmp_path, "hydra.sweeper.n_trials=2", "hydra.sweeper.n_jobs=2")
    assert run.returncode != 0
    assert "hydra/launcher=submitit_local" in run.stderr


@CARBS
@SUBMITIT
@pytest.mark.slow
def test_trials_in_flight_together_run_in_their_own_processes(tmp_path):
    run = sweep(
        tmp_path,
        "hydra.sweeper.n_trials=4",
        "hydra.sweeper.n_jobs=2",
        "hydra/launcher=submitit_local",
    )
    assert run.returncode == 0, run.stderr
    results = OmegaConf.load(tmp_path / "optimization_results.yaml")
    assert [trial.trial for trial in results.trials] == list(range(4))
    assert all(trial.score is not None for trial in results.trials)


@SUBMITIT
def test_the_watcher_describes_only_unfinished_experiments():
    from hydra_plugins.hydra_determined_launcher.launcher import DeterminedInfoWatcher

    watcher = DeterminedInfoWatcher()
    for ident in ("12", "3", "40"):
        watcher.register_job(ident)
    watcher._finished.add("40")
    assert watcher._make_command() == [
        "det",
        "experiment",
        "describe",
        "--json",
        "3,12",
    ]


@SUBMITIT
def test_the_watcher_reads_states_from_describe():
    from hydra_plugins.hydra_determined_launcher.launcher import DeterminedInfoWatcher

    output = json.dumps(
        [
            {"experiment": {"id": 3, "state": "STATE_ACTIVE"}},
            {"experiment": {"id": 12, "state": "STATE_COMPLETED"}},
            {"experiment": {"id": 40, "state": "STATE_ERROR"}},
            {"experiment": {"id": 41, "state": "STATE_CANCELED"}},
        ]
    )
    states = {
        ident: info["State"]
        for ident, info in DeterminedInfoWatcher().read_info(output).items()
    }
    assert states == {
        "3": "RUNNING",
        "12": "COMPLETED",
        "40": "FAILED",
        "41": "CANCELLED",
    }


@SUBMITIT
def test_the_submission_never_restarts_by_default(tmp_path):
    from hydra_plugins.hydra_determined_launcher.launcher import DeterminedExecutor

    executor = DeterminedExecutor(folder=tmp_path)
    executor.update_parameters(resource_pool="pool", workspace="space", timeout_min=10)
    config = yaml.safe_load(executor._make_submission_file_text("python run.py", "uid"))
    assert config["max_restarts"] == 0
    assert config["workspace"] == "space"
    assert config["resources"] == {"slots_per_trial": 1, "resource_pool": "pool"}
    assert config["entrypoint"] == "timeout -k 60 600 python run.py"


@SUBMITIT
def test_hydra_discovers_the_launcher():
    from hydra.core.plugins import Plugins
    from hydra.plugins.launcher import Launcher

    from hydra_plugins.hydra_determined_launcher.launcher import (
        DeterminedSubmititLauncher,
    )

    names = [
        launcher.__qualname__ for launcher in Plugins.instance().discover(Launcher)
    ]
    assert DeterminedSubmititLauncher.__qualname__ in names
