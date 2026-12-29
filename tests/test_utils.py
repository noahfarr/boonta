import dataclasses
import shutil
import subprocess
import sys
import types
from collections import Counter
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import lox
import numpy as np
import optax
import pytest
import zoo
from dummies import corridor
from flax import serialization, struct
from jax.sharding import PartitionSpec as P

from boonta.algorithms.wrappers.population import Population, PopulationState
from boonta.algorithms.wrappers.versus import VersusState
from boonta.artifacts import Checkpoint
from boonta.loggers import OrbaxLogger
from boonta.utils import (
    EMA,
    LogGradientNoiseState,
    get_partition_spec,
    load_checkpoint,
    log_gradient_noise,
    permute,
    resolve_checkpoint,
    resolve_checkpoints,
    save_checkpoint,
)
from boonta.utils.checkpoint import remote_parts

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
    state, _ = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    return state


def save(directory, state, **options):
    logger = OrbaxLogger(str(directory / "checkpoints"))
    logs = {"episode_statistics/episode_return": np.ones(4)}
    logger.log_artifact(Checkpoint(**options)(None, None, state, logs), step=96)
    logger.finish()


def log_scores(directory, scores, **options):
    logger = OrbaxLogger(directory=str(directory), max_to_keep=len(scores), **options)
    for step, score in enumerate(scores, start=1):
        weights = {"params": {"w": jnp.full((2,), score)}}
        logger.log_artifact(Checkpoint("checkpoint", weights, score=score), step)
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
    resumed, _ = podracer.train(restored, jax.random.key(2), 1 * podracer.batch_size)
    assert int(resumed.step) == steps + podracer.batch_size


@pytest.fixture(scope="module")
def trained_ppo():
    podracer = build_podracer(zoo.ppo)
    trained = train(podracer)
    fresh = podracer.init(jax.random.key(0))
    jax.set_mesh(None)
    return trained, fresh


@pytest.mark.parametrize(
    "fields",
    [("algorithm_state",), ("algorithm_state", "environment_state")],
    ids=["default", "with-environment"],
)
def test_resume_restores_each_saved_field_and_leaves_the_rest_fresh(
    tmp_path, trained_ppo, fields
):
    trained, fresh = trained_ppo
    save(tmp_path, trained, fields=fields)

    restored = load_checkpoint(tmp_path, fresh)

    assert set(load_checkpoint(tmp_path)) == set(fields)
    for field in ("algorithm_state", "environment_state", "timestep"):
        assert moved(getattr(fresh, field), getattr(trained, field))
        expected = trained if field in fields else fresh
        assert_restored(getattr(expected, field), getattr(restored, field))


def test_unified_filter_works_for_both_storing_and_loading(tmp_path, trained_ppo):
    trained, fresh = trained_ppo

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

    with pytest.raises(KeyError):
        load_checkpoint(full, fresh, fields=("algorithm_state.nonexistent",))
    wrong = {**fresh.algorithm_state.params, "extra": jnp.zeros((2,))}
    with pytest.raises(ValueError):
        load_checkpoint(
            full,
            fresh.replace(algorithm_state=fresh.algorithm_state.replace(params=wrong)),
            fields=("algorithm_state.params",),
        )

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

    def widen(leaf):
        if not leaf.ndim:
            return leaf
        first, *rest = leaf.shape
        return jnp.zeros((first + 1, *rest), leaf.dtype)

    wrong = jax.tree.map(widen, fresh.algorithm_state.params)

    with pytest.raises(ValueError, match="stored shape"):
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
    num_envs, *_ = loaded.carry.shape
    assert num_envs == 2 * NUM_ENVS


def test_save_and_load_checkpoint_roundtrips_with_hf_uri(tmp_path, monkeypatch):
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
    assert remote_parts("ias:/path/to/checkpoint") == ("ias", "/path/to/checkpoint")
    assert remote_parts("me@host:~/runs/a") == ("me@host", "~/runs/a")
    assert remote_parts(str(tmp_path)) is None
    assert remote_parts("C:\\runs") is None
    assert remote_parts("https://example.org/a") is None
    assert remote_parts("a/b:c") is None


def test_a_remote_run_directory_is_pulled_once_to_the_cache_at_its_latest_checkpoint(
    tmp_path, monkeypatch
):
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


def test_resolve_checkpoints_lists_every_checkpoint_of_a_run_in_step_order(tmp_path):
    log_scores(tmp_path / "checkpoints", [1.0, 3.0, 2.0])

    assert resolve_checkpoints(tmp_path) == [
        str(tmp_path / f"checkpoints/latest/{step}") for step in (1, 2, 3)
    ]
    assert resolve_checkpoints(tmp_path / "checkpoints/latest/2") == [
        str(tmp_path / "checkpoints/latest/2")
    ]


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


def test_get_partition_spec_preserves_a_wrapper_state_around_a_custom_partition_spec():
    state = VersusState(
        algorithm_state=PopulationState(
            algorithm_states=Weights(kernel=jnp.zeros((2, 4, 3)))
        ),
        opponents=jnp.zeros((2, 3)),
    )

    specs = get_partition_spec(state, P("data"))

    assert isinstance(specs, VersusState)
    assert isinstance(specs.algorithm_state, PopulationState)
    assert specs.algorithm_state.algorithm_states.kernel == P(None, "data")
    assert specs.opponents == P()


@pytest.mark.parametrize("num_minibatches", [1, 2, 4, 8])
def test_permute_draws_valid_permutations_for_every_block(num_minibatches):
    indices = np.asarray(permute(jax.random.key(0), 128, num_minibatches))
    assert indices.shape == (num_minibatches, 128)
    expected = np.broadcast_to(np.arange(num_minibatches)[:, None], indices.shape)
    np.testing.assert_array_equal(np.sort(indices, axis=0), expected)


def test_permute_is_uniform_over_all_permutations():
    indices = np.asarray(permute(jax.random.key(0), 24_000, 4)).T
    counts = Counter(map(tuple, indices.tolist()))
    assert len(counts) == 24
    assert min(counts.values()) > 850
    assert max(counts.values()) < 1150


@pytest.mark.parametrize(
    "num_minibatches,num_epochs,expected_updates",
    [(2, 1.5, 3), (2, 1.885, 3), (4, 0.5, 2), (2, 2, 4)],
)
def test_permute_supports_fractional_num_epochs(
    num_minibatches, num_epochs, expected_updates
):
    indices = np.asarray(permute(jax.random.key(0), 64, num_minibatches, num_epochs))
    assert indices.shape == (expected_updates, 64)
    assert indices.min() >= 0 and indices.max() < num_minibatches
    if expected_updates >= num_minibatches:
        full_epoch = indices[:num_minibatches]
        expected = np.broadcast_to(
            np.arange(num_minibatches)[:, None], full_epoch.shape
        )
        np.testing.assert_array_equal(np.sort(full_epoch, axis=0), expected)


def test_ema_bias_corrects_running_statistics_and_tracks_pytrees():
    first = {
        "a": jnp.asarray([[1.0, 2.0], [3.0, 6.0]]),
        "b": jnp.asarray([10.0, 20.0]),
    }
    second = {
        "a": jnp.asarray([[5.0, 4.0], [7.0, 8.0]]),
        "b": jnp.asarray([30.0, 40.0]),
    }
    decay = 0.9
    ema = EMA.blank(first, axis=(0,), decay=decay).absorb(first, axis=(0,))

    mean, var = ema.settled()
    for key in ("a", "b"):
        np.testing.assert_allclose(mean[key], np.mean(first[key], axis=0), rtol=1e-5)
        np.testing.assert_allclose(var[key], np.var(first[key], axis=0), rtol=1e-5)

    ema = ema.absorb(second, axis=(0,))
    mean, var = ema.settled()
    correction = 1.0 - decay**2
    for key in ("a", "b"):
        expected_mean = (
            decay * (1.0 - decay) * np.mean(first[key], axis=0)
            + (1.0 - decay) * np.mean(second[key], axis=0)
        ) / correction
        expected_var = (
            decay * (1.0 - decay) * np.var(first[key], axis=0)
            + (1.0 - decay) * np.var(second[key], axis=0)
        ) / correction
        np.testing.assert_allclose(mean[key], expected_mean, rtol=1e-5)
        np.testing.assert_allclose(var[key], expected_var, rtol=1e-5)


def test_ema_whitens_and_scales_arrays():
    batch = jax.random.normal(jax.random.key(0), (64, 3)) * 5.0 + 12.0
    ema = EMA.blank(batch, axis=(0,)).absorb(batch, axis=(0,))

    whitened = np.asarray(ema.whiten(batch))
    np.testing.assert_allclose(whitened.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(whitened.std(axis=0), 1.0, atol=1e-4)

    clipped = np.asarray(ema.whiten(batch, clip=0.5))
    assert np.all(np.abs(clipped) <= 0.5)
    np.testing.assert_allclose(
        ema.scale(batch), batch / ema.spread(), rtol=1e-6, atol=1e-6
    )


def test_log_gradient_noise_is_a_passthrough_and_preserves_dtypes():
    params = {
        "w": jnp.ones((4, 3), jnp.bfloat16),
        "b": jnp.zeros((3,), jnp.float32),
    }
    grads = {
        "w": jnp.full((4, 3), 0.25, jnp.bfloat16),
        "b": jnp.full((3,), -0.5, jnp.float32),
    }
    plain = optax.adam(1e-3)
    logged = optax.chain(log_gradient_noise(batch_size=32), optax.adam(1e-3))

    plain_state = plain.init(params)
    logged_state = logged.init(params)
    assert isinstance(logged_state[0], LogGradientNoiseState)

    for _ in range(3):
        plain_updates, plain_state = plain.update(grads, plain_state, params)
        (logged_updates, logged_state), _ = lox.spool(logged.update)(
            grads, logged_state, params
        )
        for left, right in zip(
            jax.tree.leaves(plain_updates), jax.tree.leaves(logged_updates)
        ):
            assert left.dtype == right.dtype
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_log_gradient_noise_recovers_b_noise_snr_and_cosine():
    dim = 200
    batch_size = 128
    true_b_noise = 500.0
    mean = jnp.ones((dim,), jnp.float32) / jnp.sqrt(float(dim))
    sigma = jnp.sqrt(true_b_noise / (batch_size * dim))
    transform = log_gradient_noise(batch_size=batch_size, prefix="grad", decay=0.95)
    params = {"w": jnp.zeros((dim,), jnp.float32)}

    def run(key):
        state = transform.init(params)

        def step(carry, step_key):
            grad = {"w": mean + sigma * jax.random.normal(step_key, (dim,))}
            _, carry = transform.update(grad, carry, params)
            return carry, None

        return jax.lax.scan(step, state, jax.random.split(key, 300))[0]

    _, logs = jax.jit(lox.spool(run))(jax.random.key(0))
    b_noise = np.asarray(logs["grad/b_noise"])
    snr = np.asarray(logs["grad/gradient_snr"])
    cosine = np.asarray(logs["grad/gradient_cosine"])

    assert np.isnan(b_noise[0])
    assert np.isnan(snr[0])
    assert np.isnan(cosine[0])
    expected_snr = batch_size / true_b_noise
    expected_cosine = 1.0 / np.sqrt(1.0 + true_b_noise / batch_size)
    np.testing.assert_allclose(b_noise[-1], true_b_noise, rtol=0.15)
    np.testing.assert_allclose(snr[-1], expected_snr, rtol=0.15)
    np.testing.assert_allclose(cosine[-1], expected_cosine, rtol=0.08)


def test_log_gradient_noise_handles_noiseless_and_zero_signal_limits():
    params = {"w": jnp.zeros((16,), jnp.float32)}
    transform = log_gradient_noise(batch_size=64, decay=0.5)
    constant = {"w": jnp.ones((16,), jnp.float32)}

    def run_clean():
        state = transform.init(params)
        for _ in range(4):
            _, state = transform.update(constant, state, params)
        return state

    _, clean_logs = lox.spool(run_clean)()
    np.testing.assert_allclose(
        np.asarray(clean_logs["optimizer/b_noise"])[-1], 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(clean_logs["optimizer/gradient_cosine"])[-1], 1.0, atol=1e-6
    )

    def run_zero_signal(key):
        state = transform.init(params)

        def step(carry, step_key):
            grad = {"w": jax.random.normal(step_key, (16,))}
            _, carry = transform.update(grad, carry, params)
            return carry, None

        return jax.lax.scan(step, state, jax.random.split(key, 20))[0]

    _, noise_logs = jax.jit(lox.spool(run_zero_signal))(jax.random.key(1))
    for metric in (
        "optimizer/b_noise",
        "optimizer/gradient_snr",
        "optimizer/gradient_cosine",
    ):
        assert not np.any(np.isinf(np.asarray(noise_logs[metric])))


def test_log_gradient_noise_trains_and_checkpoints_with_ppo(tmp_path):
    podracer = build_podracer(zoo.ppo)
    minibatch_size = podracer.batch_size // podracer.algorithm.num_minibatches
    podracer.algorithm.optimizer = optax.chain(
        log_gradient_noise(batch_size=minibatch_size),
        podracer.algorithm.optimizer,
    )
    fresh = podracer.init(jax.random.key(0))
    trained, logs = podracer.train(fresh, jax.random.key(1), 2 * podracer.batch_size)
    jax.set_mesh(None)

    assert "optimizer/b_noise" in logs
    assert "optimizer/gradient_snr" in logs
    assert "optimizer/gradient_cosine" in logs
    assert np.isfinite(np.asarray(logs["optimizer/gradient_snr"])).any()

    save(tmp_path, trained)
    restored = load_checkpoint(tmp_path, fresh)
    assert_restored(trained.algorithm_state, restored.algorithm_state)
