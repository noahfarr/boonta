import ast
import importlib
import importlib.util
import os
import pkgutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from dummies import publish
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.errors import (
    ConfigCompositionException,
    InstantiationException,
    MissingConfigException,
)
from hydra.utils import instantiate

from boonta.algorithms.wrappers import RND
from hangar import recipes, system_monitor
from hangar.debrief import debrief

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "hangar/config"
SMALL = ["environment.num_envs=32", "++buffer.max_size=1024", "mesh.num_devices=1"]


def installed(*modules):
    def found(module):
        spec = importlib.util.find_spec(module)
        return spec is not None and spec.origin is not None

    missing = [module for module in modules if not found(module)]
    return f"needs {', '.join(missing)}" if missing else None


def rom(path):
    return None if (ROOT / path).exists() else f"needs {path}, which is not committed"


def supplied(variable):
    path = os.environ.get(variable)
    return (
        None
        if path and Path(path).exists()
        else f"needs a ROM at ${variable}, which is not committed"
    )


def cached(repo_id):
    from huggingface_hub import try_to_load_from_cache

    found = isinstance(try_to_load_from_cache(repo_id, "config.json"), str)
    return None if found else f"needs {repo_id} in the Hugging Face cache"


def hopper_dataset(directory):
    generator = np.random.default_rng(0)
    dataset_id = publish(
        [
            SimpleNamespace(
                observations=generator.normal(size=(9, 11)),
                actions=generator.uniform(-1, 1, size=(8, 3)),
                rewards=generator.normal(size=8),
                terminations=np.zeros(8, bool),
                truncations=np.eye(8, dtype=bool)[-1],
            )
            for _ in range(16)
        ],
        "dummy/hopper/expert-v0",
    )
    return [f"dataset.dataset_id={dataset_id}", "algorithm.batch_size=64"]


def hopper_pool(directory):
    return hopper_dataset(directory) + ["dataset.kwargs.pool_size=64"]


def kinetix_environment(env_id=None):
    from kinetix.environment import StaticEnvParams

    from boonta import environments

    static = StaticEnvParams(
        num_polygons=6, num_circles=3, num_joints=2, num_thrusters=2, frame_skip=2
    )
    env = environments.make(
        "kinetix",
        env_id,
        kwargs={
            "action_type": "multi_discrete",
            "observation_type": "symbolic_entity",
            "static_env_params": static,
        },
    )
    return static, env


def kinetix_dataset(directory):
    import zarr

    trajectories, steps = 8, 8
    static, env = kinetix_environment()
    env_state, _ = env.init(jax.random.key(0))
    width = static.num_motor_bindings + static.num_thruster_bindings
    fields = {
        "env_state/" + jax.tree_util.keystr(path, simple=True, separator="/"): np.stack(
            [np.asarray(leaf)] * steps
        )
        for path, leaf in jax.tree_util.tree_flatten_with_path(env_state)[0]
    }
    fields |= {
        "action": np.ones((steps, width), np.int32),
        "action_mask": np.ones((steps, width), bool),
        "done": np.eye(steps, dtype=bool)[-1],
    }
    records = np.zeros(
        trajectories,
        [
            (name, value.dtype, (steps, 1, *value.shape[1:]))
            for name, value in fields.items()
        ],
    )
    for name, value in fields.items():
        records[name] = value[:, None]
    group = zarr.open_group(str(directory), mode="w")
    for shard in ("shard_000", "shard_001"):
        group.array(shard, records)
    return [
        f"dataset.dataset_id={directory}",
        "dataset.kwargs.batch_size=4",
        f"podracer.batch_shape=[4,{steps}]",
    ]


def few_resets(directory):
    return ["environment.auto_reset.ratio=8"]


def small_population(directory):
    return ["algorithm.population_size=8"]


def fineweb_dataset(directory):
    path = directory / "train.bin"
    (np.arange(256, dtype="<u2") % 32).tofile(path)
    return [
        f"dataset.dataset_id={path}",
        "dataset.kwargs.pool_size=4",
        "dataset.kwargs.length=16",
        "algorithm.batch_size=4",
        "recipe.vocab_size=32",
        "cell.features=16",
        "cell.num_layers=1",
        "cell.num_heads=2",
        "cell.context_length=16",
        "dtype=float32",
    ]


MINATAR = "gymnax/minatar/breakout"
HOPPER = "brax/mujoco/hopper"

CASES = [
    ("ppo", "gymnasium/cartpole", installed("gymnasium"), False),
    ("ppo", "gymnasium/atari/breakout", installed("ale_py"), False),
    ("dqn", "gymnasium/minatar/breakout", installed("minatar"), False),
    ("ppo", "gymnax/classic_control/cartpole", None, False),
    ("ppo", "gymnax/bsuite/deep_sea", None, False),
    ("ppo", "dune_sea/chain_of_forks", None, False),
    ("recurrent_ppo", "dune_sea/t_maze", None, False),
    ("ppo", MINATAR, None, False),
    ("dqn", MINATAR, None, False),
    ("pqn", MINATAR, None, False),
    ("grpo", MINATAR, None, False),
    ("eggroll", MINATAR, None, small_population),
    ("eggroll", "gymnax/classic_control/cartpole", None, small_population),
    ("eggroll", HOPPER, installed("brax"), small_population),
    ("recurrent_ppo", MINATAR, None, False),
    ("recurrent_dqn", MINATAR, None, False),
    ("recurrent_pqn", MINATAR, None, False),
    ("ppo", HOPPER, installed("brax"), False),
    ("sac", HOPPER, installed("brax"), False),
    ("reppo", HOPPER, installed("brax"), False),
    ("recurrent_sac", HOPPER, installed("brax"), False),
    ("bc", HOPPER, installed("brax"), hopper_dataset),
    ("bc", HOPPER, installed("brax"), hopper_pool),
    ("iql", HOPPER, installed("brax"), hopper_dataset),
    ("bc", "gymnasium/mujoco/hopper", installed("mujoco"), hopper_dataset),
    ("iql", "gymnasium/mujoco/hopper", installed("mujoco"), hopper_dataset),
    ("recurrent_bc", "kinetix/kinetix", installed("kinetix", "zarr"), kinetix_dataset),
    ("ppo", "kinetix/kinetix", installed("kinetix"), False),
    ("recurrent_ppo", "kinetix/kinetix", installed("kinetix"), False),
    ("recurrent_ppo", "jaxued/maze", installed("jaxued"), False),
    ("recurrent_ppo", "jaxued/cartpole", installed("jaxued"), False),
    ("recurrent_ppo", "jaxued/acrobot", installed("jaxued"), False),
    ("recurrent_ppo", "jaxued/pendulum", installed("jaxued"), False),
    ("ppo", "jumanji/sokoban", installed("jumanji"), False),
    ("recurrent_ppo", "jumanji/sokoban", installed("jumanji"), False),
    (
        "ppo",
        "mujoco_playground/dm_control_suite/cartpole_balance",
        installed("mujoco_playground"),
        False,
    ),
    ("ppo", "craftax/craftax_classic/symbolic", installed("craftax"), few_resets),
    ("ppo", "jaxtari/pong", installed("jaxtari"), few_resets),
    ("ppo", "xland_minigrid/minigrid/empty_5x5", installed("xminigrid"), False),
    ("ippo", "dune_sea/connectx", None, False),
    ("ippo", "bluffjax/kuhn_poker", installed("bluffjax"), False),
    ("ippo", "bluffjax/goofspiel", installed("bluffjax"), False),
    ("ippo", "jaxmarl/smax/3m", installed("jaxmarl"), False),
    ("mappo", "jaxmarl/smax/3m", installed("jaxmarl"), False),
    ("ippo", "mapox/find_return", installed("mapox"), False),
    (
        "recurrent_ppo",
        "ale/montezuma",
        installed("ale_py") or rom("boonta/environments/ale/ffi/vendor/ale"),
        False,
    ),
    ("ppo", "isaaclab/classic/cartpole", installed("isaaclab"), False),
    (
        "recurrent_ppo",
        "peanut_gb/pokemon_red",
        rom("boonta/environments/peanut_gb/roms/pokemon_red.gb"),
        False,
    ),
    (
        "recurrent_ppo",
        "pynes/super_mario_bros",
        installed("pynes") or supplied("BOONTA_SMB_ROM"),
        False,
    ),
    ("recurrent_ppo", "dune_sea/wordle", cached("Qwen/Qwen3-0.6B"), False),
    ("recurrent_grpo", "dune_sea/wordle", cached("Qwen/Qwen3-0.6B"), False),
    ("recurrent_grpo", "dune_sea/guess_number", cached("Qwen/Qwen3-0.6B"), False),
    ("recurrent_bc", "fineweb", None, fineweb_dataset),
    (
        "flow_grpo",
        "libero/libero_spatial/task_0",
        installed("libero") or cached("lerobot/pi0_libero_base"),
        False,
    ),
]


def configure(algorithm, environment, *overrides):
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        overrides = [f"algorithm={algorithm}", f"environment={environment}", *overrides]
        return compose("train", overrides=overrides, return_hydra_config=True)


def shrink(cfg):
    if "rollout_length" in cfg.podracer:
        cfg.podracer.rollout_length = 4
    if "ratio" in (cfg.environment.get("auto_reset") or {}):
        cfg.environment.auto_reset.ratio = cfg.environment.num_envs
    return cfg


def test_every_recipe_has_a_smoke_case():
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        covered = {
            compose(
                "train",
                overrides=[f"algorithm={algorithm}", f"environment={environment}"],
            ).recipe._target_
            for algorithm, environment, *_ in CASES
        }
    served = {
        f"{module.name}.make"
        for module in pkgutil.iter_modules(recipes.__path__, f"{recipes.__name__}.")
        if hasattr(importlib.import_module(module.name), "make")
    }
    assert covered >= served


def test_a_combination_no_recipe_serves_fails_to_compose():
    with pytest.raises(
        MissingConfigException, match="recipe/dqn/brax/mujoco/ant/default"
    ):
        configure("dqn", "brax/mujoco/ant")
    with pytest.raises(ConfigCompositionException, match="intrinsic_reward"):
        configure("dqn", MINATAR, "intrinsic_reward=rnd")
    with pytest.raises(ConfigCompositionException, match="recipe.encodr"):
        configure("ppo", MINATAR, "recipe.encodr=linear")


APPLICATION = {"hangar", "hydra", "hydra_plugins", "omegaconf"}
LIBRARY = sorted((ROOT / "boonta").rglob("*.py"))


def imported(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module


def test_no_library_module_imports_the_application():
    crossings = {
        str(path.relative_to(ROOT)): found
        for path in LIBRARY
        if (
            found := [
                name for name in imported(path) if name.split(".")[0] in APPLICATION
            ]
        )
    }
    assert crossings == {}


def test_hyperparameters_cover_everything_below_their_path():
    assert configure("ppo", "gymnax/minatar/asterix").num_steps == 20_000_000
    assert configure("ppo", "isaaclab/classic/ant").algorithm.num_minibatches == 4
    assert configure("ppo", "isaaclab/classic/ant").recipe.learning_rate == 5e-4


def test_a_curriculum_takes_its_settings_from_the_recipe_of_its_environment():
    default = configure("ppo", "kinetix/kinetix")
    plr = configure("ppo", "kinetix/holdout_m", "curriculum=plr")
    assert default.hydra.runtime.choices.recipe == "ppo/kinetix/kinetix/default"
    assert plr.hydra.runtime.choices.recipe == "ppo/kinetix/holdout_m/plr"
    assert plr.environment.num_envs == default.environment.num_envs
    assert (
        plr.curriculum.generate_level._target_
        == "boonta.environments.kinetix.level_sampler"
    )
    with pytest.raises(
        MissingConfigException, match="recipe/ppo/gymnax/minatar/breakout/plr"
    ):
        configure("ppo", MINATAR, "curriculum=plr")
    maze = configure("recurrent_ppo", "jaxued/maze", "curriculum=plr")
    assert maze.hydra.runtime.choices.recipe == "recurrent_ppo/jaxued/maze/plr"
    assert (
        maze.environment.num_envs
        == configure("recurrent_ppo", "jaxued/maze").environment.num_envs
    )
    cartpole = configure("recurrent_ppo", "jaxued/cartpole", "curriculum=plr")
    assert cartpole.curriculum.replay_probability == 0.8


@pytest.mark.parametrize("overrides, seed", [((), 0), (("hydra.job.num=3",), 3)])
def test_a_sweep_seeds_each_trial_with_its_number(overrides, seed):
    cfg = configure("ppo", MINATAR, *overrides)
    HydraConfig.instance().set_config(cfg)
    assert cfg.seed == seed


def test_only_carbs_sweeps_the_search_space():
    assert "search_space" not in configure("dqn", MINATAR)
    plain = configure("ippo", "dune_sea/connectx", "hydra.mode=MULTIRUN")
    assert len(plain.search_space) == 13
    assert plain.hydra.sweeper.params is None


@pytest.mark.skipif(bool(installed("carbs")), reason="needs carbs")
def test_carbs_reads_the_search_space():
    swept = configure("ippo", "dune_sea/connectx", "hydra/sweeper=carbs")
    params = instantiate(swept.hydra.sweeper).search.params
    assert len(params) == 13
    assert params["recipe.learning_rate"].center == 1.46e-3


@pytest.mark.slow
@pytest.mark.parametrize(
    "algorithm, environment, missing, extra",
    [
        pytest.param(
            *case,
            id=f"{case[0]}-{case[1]}",
            marks=pytest.mark.skipif(case[2] is not None, reason=str(case[2])),
        )
        for case in CASES
    ],
)
def test_every_recipe_builds_and_runs_one_update(
    algorithm, environment, missing, extra, tmp_path, monkeypatch
):
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))
    overrides = SMALL + (extra(tmp_path) if extra else [])
    cfg = shrink(configure(algorithm, environment, *overrides))
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    jax.set_mesh(instantiate(cfg.mesh))

    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 1)
    if environment == "fineweb":
        assert np.isfinite(np.asarray(logs["network/nll"])).all()
        assert int(state.step) == cfg.algorithm.batch_size * cfg.dataset.kwargs.length
    for name, values in logs.items():
        values = np.asarray(values, dtype=np.float64)
        assert not np.isinf(values).any(), name
    podracer.close(state)


@pytest.mark.slow
def test_the_ppo_recipe_explores_with_rnd_when_asked():
    plain = shrink(configure("ppo", MINATAR, *SMALL))
    HydraConfig.instance().set_config(plain)
    assert not isinstance(recipes.make(plain).algorithm, RND)

    cfg = shrink(configure("ppo", MINATAR, *SMALL, "intrinsic_reward=rnd"))
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    assert isinstance(podracer.algorithm, RND)
    jax.set_mesh(instantiate(cfg.mesh))

    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 1)
    assert "rnd/distillation_error" in logs
    assert np.isfinite(
        np.asarray(logs["rnd/distillation_error"], dtype=np.float64)
    ).all()
    podracer.close(state)


@pytest.mark.parametrize("algorithm", ["recurrent_ppo", "recurrent_grpo"])
def test_a_wordle_recipe_loads_the_model_its_config_names(algorithm, monkeypatch):
    cfg = configure(algorithm, "dune_sea/wordle", "recipe.repo_id=someone/else")
    recipe = importlib.import_module(f"hangar.recipes.{algorithm}_wordle")
    loaded = []

    def refuse(repo_id):
        loaded.append(repo_id)
        raise LookupError(repo_id)

    monkeypatch.setattr(recipe, "load_config", refuse)
    with pytest.raises(InstantiationException, match="someone/else"):
        instantiate(cfg.recipe)
    assert loaded == ["someone/else"]


@pytest.mark.parametrize(
    "environment, missing",
    [
        pytest.param(MINATAR, installed("gymnax"), id="minatar"),
        pytest.param("brax/mujoco/hopper", installed("brax"), id="brax"),
    ],
)
def test_the_ppo_recipes_build_separate_actor_and_critic_networks(environment, missing):
    if missing:
        pytest.skip(missing)
    cfg = shrink(configure("ppo", environment, *SMALL))
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)
    head = podracer.init(jax.random.key(0)).algorithm_state.params["params"]["head"]
    assert {"actor", "critic"} <= set(head)


@pytest.mark.parametrize("environment", [HOPPER, "gymnasium/mujoco/hopper"])
def test_brax_and_gymnasium_hopper_read_the_same_minari_dataset(environment):
    cfg = configure("bc", environment)
    assert cfg.dataset.dataset_id == "mujoco/hopper/expert-v0"


KINETIX = pytest.mark.skipif(
    installed("kinetix", "zarr") is not None, reason=str(installed("kinetix", "zarr"))
)


@KINETIX
@pytest.mark.parametrize("prior", [False, True])
def test_kinetix_entities_see_the_previous_action_only_when_asked(prior):
    import jax.numpy as jnp

    from hangar.recipes.recurrent_bc_kinetix import Entities, cardinality

    static, env = kinetix_environment()
    _, timestep = env.init(jax.random.key(0))
    values = cardinality(static)
    obs = {
        "entities": jax.tree.map(lambda leaf: leaf[None, None], timestep.obs),
        "mask": jnp.ones((1, 1, len(values)), bool),
    }
    action = jnp.zeros((1, 1, len(values)), jnp.int32)
    entities = Entities(
        features=16, num_layers=1, num_heads=2, values=values, prior=prior
    )
    params = entities.init(jax.random.key(0), obs, action)
    assert ("Embed_0" in params["params"]) == prior


@KINETIX
def test_kinetix_evaluation_reports_a_success_rate():
    import jax.numpy as jnp
    import lox

    from boonta.environments.wrappers import RecordEpisodeStatistics, SameStepAutoReset
    from hangar.recipes.recurrent_bc_kinetix import Scored, cardinality

    static, env = kinetix_environment()
    time_limit = env.time_limit()
    env = Scored(RecordEpisodeStatistics(SameStepAutoReset(env, num_envs=4)))
    action = jnp.zeros((4, len(cardinality(static))), jnp.int32)

    def roll(key):
        state, _ = env.init(key)

        def once(state, key):
            state, _ = env.step(key, state, action)
            return state, None

        state, _ = jax.lax.scan(once, state, jax.random.split(key, time_limit + 1))
        return state

    _, logs = jax.jit(lox.spool(roll))(jax.random.key(0))
    rates = np.asarray(logs["episode_statistics/success_rate"])
    finished = rates[~np.isnan(rates)]
    assert finished.size
    assert np.all(np.isin(finished, [0.0, 1.0]))


@KINETIX
def test_kinetix_restarts_at_the_level_it_is_given_and_observes_it():
    _, env = kinetix_environment()
    state, _ = env.init(jax.random.key(0))
    level, timestep = env.init(jax.random.key(1))
    assert any(
        not np.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(state), jax.tree.leaves(level))
    )
    state = env.update(state, jax.random.key(2), theta=level)
    for started, given in zip(jax.tree.leaves(state), jax.tree.leaves(level)):
        np.testing.assert_array_equal(started, given)
    for seen, shown in zip(
        jax.tree.leaves(env.observe(state)), jax.tree.leaves(timestep.obs)
    ):
        np.testing.assert_array_equal(seen, shown)


@KINETIX
def test_kinetix_holdout_draws_distinct_levels():
    from omegaconf import OmegaConf

    names = OmegaConf.load(CONFIG / "environment/kinetix/holdout_m.yaml").env_id
    assert len(names) == 24
    _, env = kinetix_environment(list(names))
    seen = [
        np.asarray(env.init(jax.random.key(seed))[1].obs.polygons) for seed in range(12)
    ]
    assert any(not np.array_equal(seen[0], other) for other in seen[1:])


@pytest.mark.slow
@KINETIX
def test_kinetix_evaluates_on_the_levels_the_dataset_reserved(tmp_path):
    overrides = kinetix_dataset(tmp_path) + [
        "environment.num_envs=4",
        "+dataset.kwargs.val_shards=1",
    ]
    cfg = configure("recurrent_bc", "kinetix/holdout_levels", *overrides)
    HydraConfig.instance().set_config(cfg)
    podracer = recipes.make(cfg)

    _, reference = kinetix_environment()[1].init(jax.random.key(0))
    state = podracer.init(jax.random.key(1))
    polygons = np.asarray(state.timestep.obs["entities"].polygons)
    np.testing.assert_allclose(
        polygons, np.broadcast_to(reference.obs.polygons, polygons.shape)
    )

    state, _ = podracer.evaluate(state, jax.random.key(2), 4)
    podracer.close(state)


def test_importing_every_recipe_leaves_jax_uninitialised():
    command = (
        "import jax._src.xla_bridge as xla_bridge; from hangar import recipes; "
        "assert not xla_bridge.backends_are_initialized()"
    )
    subprocess.run([sys.executable, "-c", command], check=True, cwd=ROOT)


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


def test_the_system_monitor_counts_the_steps_taken_since_it_last_reported(monkeypatch):
    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(system_monitor.time, "monotonic", lambda: next(clock))
    monitor = system_monitor.SystemMonitor()

    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 50.0
    assert monitor.metrics(num_steps=1000)["monitor/SPS"].item() == 100.0


def test_the_system_monitor_leaves_compilation_out_of_the_steps_per_second(monkeypatch):
    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(system_monitor.time, "monotonic", lambda: next(clock))
    monitor = system_monitor.SystemMonitor()
    monitor.record_compilation("/jax/core/compile/backend_compile_duration", 5.0)

    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 100.0
    assert monitor.metrics(num_steps=500)["monitor/SPS"].item() == 50.0


RUN = [
    "algorithm=ppo",
    "environment=gymnax/minatar/breakout",
    "environment.num_envs=64",
    "num_steps=2048",
    "num_epochs=2",
    "dtype=float32",
]
LEARNING = ("actor/", "critic/", "training/")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        _, port = sock.getsockname()
        return port


def launch(directory: Path, devices: int, overrides: list[str], output: Path, **slurm):
    environment = {
        k: v for k, v in os.environ.items() if not k.startswith("SLURM_")
    } | {
        "JAX_PLATFORMS": "cpu",
        "JAX_CPU_COLLECTIVES_IMPLEMENTATION": "gloo",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
        ),
        **slurm,
    }
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / "hangar/train.py"), *RUN, *overrides]
    with output.open("w") as log:
        return subprocess.Popen(
            command, cwd=directory, env=environment, stdout=log, stderr=log
        )


def task(index: int, port: int) -> dict[str, str]:
    return {
        "SLURM_JOB_ID": "4242",
        "SLURM_STEP_NODELIST": "localhost",
        "SLURM_NTASKS": "2",
        "SLURM_STEP_NUM_TASKS": "2",
        "SLURM_PROCID": str(index),
        "SLURM_LOCALID": str(index),
        "JAX_COORDINATOR_ADDRESS": f"localhost:{port}",
    }


def evaluate(directory: Path, overrides: list[str]) -> np.ndarray:
    environment = {
        k: v for k, v in os.environ.items() if not k.startswith("SLURM_")
    } | {
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
        ),
    }
    command = [
        sys.executable,
        str(ROOT / "hangar/evaluate.py"),
        *RUN[:2],
        "dtype=float32",
        "~artifact",
        "logger=file",
        f"hydra.run.dir={directory}",
        *overrides,
    ]
    finished = subprocess.run(
        command,
        check=False,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr[-4000:]
    with np.load(directory / "metrics.npz") as metrics:
        return metrics["evaluation/episode_return"]


@pytest.mark.slow
def test_a_run_keeps_its_untrained_policy_which_evaluate_plays_without_a_checkpoint(
    tmp_path,
):
    output = tmp_path / "train.log"
    run = launch(
        tmp_path / "train", 1, ["logger=[file,orbax]", "hydra.run.dir=."], output
    )
    assert run.wait(timeout=600) == 0, output.read_text()[-4000:]
    checkpoints = tmp_path / "train" / "checkpoints" / "latest"
    assert "0" in {path.name for path in checkpoints.iterdir()}

    untrained = evaluate(tmp_path / "untrained", [])
    saved = evaluate(tmp_path / "saved", [f"checkpoint={checkpoints / '0'}"])
    np.testing.assert_array_equal(untrained, saved)


@pytest.mark.slow
def test_a_run_across_two_processes_equals_the_same_run_in_one(tmp_path):
    port = free_port()
    outputs = [tmp_path / f"process{index}.log" for index in range(2)] + [
        tmp_path / "single.log"
    ]
    runs = [
        launch(
            tmp_path / "cluster",
            2,
            ["num_processes=2", "logger=[file,orbax]", "+artifact=[checkpoint]"],
            output,
            **task(index, port),
        )
        for index, output in zip(range(2), outputs)
    ] + [
        launch(tmp_path / "single", 4, ["logger=file", "hydra.run.dir=."], outputs[-1])
    ]

    for run, output in zip(runs, outputs):
        assert run.wait(timeout=900) == 0, output.read_text()[-4000:]

    shared = tmp_path / "cluster/outputs/4242-0"
    together = np.load(shared / "metrics.npz")
    alone = np.load(tmp_path / "single/metrics.npz")
    learning = [key for key in alone.files if key.startswith(LEARNING)]
    assert learning
    for key in learning:
        np.testing.assert_allclose(
            together[key], alone[key], rtol=1e-4, atol=1e-6, err_msg=key
        )

    latest = {path.name for path in (shared / "checkpoints/latest").iterdir()}
    assert "2048" in latest
    assert any((shared / "checkpoints/best").iterdir())

    first, second, _ = (output.read_text() for output in outputs)
    assert "Evaluate this run with" in first and "Evaluate this run with" not in second
