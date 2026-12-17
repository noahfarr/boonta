from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from dummies import publish
from omegaconf import OmegaConf

from boonta import datasets
from boonta.datasets.kinetix import Kinetix
from boonta.datasets.minari import Minari, convert, stack

LENGTHS = [5, 1, 7, 3]
CONFIGS = Path(__file__).parents[1] / "hangar/config/dataset"
MANY = [3 + index % 5 for index in range(20)]


def episode(length, index, dict_obs=False):
    flags = np.zeros((length,), bool)
    flags[-1] = index % 2 == 0
    observations = 100.0 * index + np.arange(length + 1, dtype=np.float64)[:, None]
    return SimpleNamespace(
        observations={"position": observations, "velocity": -observations}
        if dict_obs
        else observations,
        actions=100.0 * index
        + np.arange(length * 2, dtype=np.float64).reshape(length, 2)
        + 1,
        rewards=100.0 * index + np.arange(1, length + 1, dtype=np.float64),
        terminations=flags,
        truncations=~flags,
    )


def episodes(lengths=LENGTHS, dict_obs=False):
    return [episode(length, index, dict_obs) for index, length in enumerate(lengths)]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))

    def write(lengths=LENGTHS, dict_obs=False):
        return publish(episodes(lengths, dict_obs))

    return write


def rows(trajectory):
    return jax.tree.map(lambda leaf: np.swapaxes(leaf, 0, 1), trajectory)


def whole(archive, dict_obs=False):
    dataset = Minari(archive(dict_obs=dict_obs))
    return rows(dataset.sample(jax.random.key(0), dataset.size))


def streamed(archive, dict_obs=False):
    dataset = Minari(archive(dict_obs=dict_obs))
    return rows(dataset.sample(jax.random.key(0), sum(LENGTHS) - 1))


SOURCES = [whole, streamed]


@pytest.mark.parametrize("source", SOURCES)
def test_first_marks_episode_starts_and_carries_the_previous_step(source, archive):
    trajectories = source(archive)
    index = np.asarray(trajectories.timesteps.reward[:, 1]) % 100
    starts = index == 1

    np.testing.assert_array_equal(
        np.asarray(trajectories.timesteps.terminated[:, 0]), starts
    )
    np.testing.assert_array_equal(
        np.asarray(trajectories.timesteps.reward[:, 0])[starts], 0.0
    )
    later = ~starts
    np.testing.assert_array_equal(
        np.asarray(trajectories.timesteps.reward[:, 0])[later],
        np.asarray(trajectories.timesteps.reward[:, 1])[later] - 1,
    )


@pytest.mark.parametrize("source", SOURCES)
def test_observations_are_paired_one_step_apart(source, archive):
    trajectories = source(archive)
    np.testing.assert_array_equal(
        np.asarray(trajectories.timesteps.obs[:, 1]),
        np.asarray(trajectories.timesteps.obs[:, 0]) + 1,
    )


@pytest.mark.parametrize("source", SOURCES)
def test_flags_stay_boolean_and_values_single_precision(source, archive):
    trajectories = source(archive)
    for flag in (
        trajectories.timesteps.terminated,
        trajectories.timesteps.truncated,
    ):
        assert flag.dtype == np.bool_
    assert trajectories.timesteps.obs.dtype == np.float32
    assert trajectories.timesteps.reward.dtype == np.float32


@pytest.mark.parametrize("source", SOURCES)
def test_dict_observations_survive_the_round_trip(source, archive):
    trajectories = source(archive, dict_obs=True)
    position, velocity = (
        trajectories.timesteps.obs[name] for name in ("position", "velocity")
    )
    np.testing.assert_array_equal(np.asarray(velocity), -np.asarray(position))


def test_a_whole_dataset_matches_the_episodes_it_was_written_from(archive):
    expected = jax.tree.map(stack, *[convert(e) for e in episodes(dict_obs=True)])
    got = whole(archive, dict_obs=True)
    jax.tree.map(np.testing.assert_array_equal, got, expected)
    for got_leaf, expected_leaf in zip(jax.tree.leaves(got), jax.tree.leaves(expected)):
        assert got_leaf.dtype == expected_leaf.dtype


def test_asking_for_the_whole_dataset_or_more_returns_all_of_it_once(archive):
    dataset = Minari(archive())
    assert dataset.size == sum(LENGTHS)
    everything = dataset.sample(jax.random.key(0), dataset.size)
    jax.tree.map(
        np.testing.assert_array_equal,
        everything,
        dataset.sample(jax.random.key(1), dataset.size + 3),
    )
    rewards = np.asarray(everything.timesteps.reward[1])
    assert len(set(rewards.tolist())) == sum(LENGTHS)


def test_a_smaller_sample_holds_distinct_transitions(archive):
    samples = Minari(archive()).sample(jax.random.key(0), 7)
    rewards = np.asarray(samples.timesteps.reward[1])
    assert len(rewards) == 7
    assert len(set(rewards.tolist())) == 7


def runs(rewards):
    episode, step = np.divmod(rewards.astype(np.int64), 100)
    cuts = np.flatnonzero(np.diff(episode)) + 1
    return [
        (int(owner[0]), steps)
        for owner, steps in zip(np.split(episode, cuts), np.split(step, cuts))
    ]


@pytest.mark.parametrize("seed", range(4))
def test_a_sample_is_whole_episodes_with_only_the_last_cut_short(seed, archive):
    samples = rows(Minari(archive(MANY)).sample(jax.random.key(seed), 20))

    found = runs(np.asarray(samples.timesteps.reward[:, 1]))
    *complete, (_, _) = found
    assert sum(len(steps) for _, steps in found) == 20
    for _, steps in found:
        np.testing.assert_array_equal(steps, np.arange(1, len(steps) + 1))
    for owner, steps in complete:
        assert len(steps) == MANY[owner]
    assert len({owner for owner, _ in found}) == len(found)


def test_samples_depend_only_on_the_key(archive):
    dataset = Minari(archive(MANY))
    first, again, other = (
        np.asarray(dataset.sample(jax.random.key(seed), 20).timesteps.reward[1])
        for seed in (0, 0, 1)
    )

    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_the_config_hands_minari_only_its_dataset_id(monkeypatch):
    received = {}
    monkeypatch.setitem(
        datasets.registry,
        "minari",
        lambda dataset_id, **kwargs: received.update(kwargs),
    )
    run = OmegaConf.merge(
        {"environment": {"env_id": "hopper"}, "mesh": {"num_devices": 2}},
        {"dataset": OmegaConf.load(CONFIGS / "minari/mujoco/expert.yaml")},
    )
    datasets.make(**run.dataset)
    assert received == {}


TRAJECTORIES, STEPS, DIMS = 2, 6, 3
ENDS = np.array(
    [[False, False, True, False, False, True], [False, True, False, False, True, False]]
)
STARTS = np.array(
    [[True, False, False, True, False, False], [True, False, True, False, False, True]]
)


def manager():
    action = np.arange(TRAJECTORIES * STEPS * DIMS, dtype=np.int32) + 1
    batch = SimpleNamespace(
        action=action.reshape(TRAJECTORIES, STEPS, DIMS),
        action_mask=np.ones((TRAJECTORIES, STEPS, DIMS), bool),
        done=ENDS,
        env_state=np.zeros((TRAJECTORIES, STEPS, 1), np.float32),
    )
    return SimpleNamespace(
        load_next_batch=lambda: batch, batch_size=TRAJECTORIES, length=1
    )


def kinetix_sample():
    dataset = Kinetix(manager(), render=None, batch_size=TRAJECTORIES)
    return dataset.sample(jax.random.key(0), TRAJECTORIES)


def test_kinetix_marks_starts_and_shifts_the_label_out_of_view():
    trajectory = kinetix_sample()
    action = manager().load_next_batch().action
    np.testing.assert_array_equal(np.asarray(trajectory.dones).T, STARTS)
    np.testing.assert_array_equal(
        np.swapaxes(np.asarray(trajectory.actions), 0, 1), action
    )
    length, *_ = trajectory.actions.shape
    assert length == Kinetix(manager(), render=None, batch_size=TRAJECTORIES).length


def test_kinetix_joins_the_managers_batches_into_as_many_samples_as_asked():
    dataset = Kinetix(manager(), render=None, batch_size=TRAJECTORIES)
    assert dataset.size == TRAJECTORIES
    actions = np.asarray(dataset.sample(jax.random.key(0), 3).actions)
    assert actions.shape == (STEPS, 3, DIMS)
    np.testing.assert_array_equal(actions[:, 2], actions[:, 0])


def fineweb(tmp_path):
    from boonta.datasets.fineweb import FineWeb

    path = tmp_path / "train.bin"
    np.arange(4096, dtype="<u2").tofile(path)
    return FineWeb(str(path), length=8)


def test_fineweb_samples_windows_of_consecutive_tokens(tmp_path):
    dataset = fineweb(tmp_path)
    batch = dataset.sample(jax.random.key(0), 5)
    tokens = np.asarray(batch.timesteps.obs)
    assert tokens.shape == (9, 5)
    np.testing.assert_array_equal(np.diff(tokens, axis=0), 1)
    np.testing.assert_array_equal(np.asarray(batch.actions), tokens[1:])
    np.testing.assert_array_equal(np.asarray(batch.timesteps.terminated)[0], True)
    length, *_ = batch.actions.shape
    assert length == dataset.length
    assert dataset.size is None


def test_fineweb_samples_depend_only_on_the_key(tmp_path):
    dataset = fineweb(tmp_path)
    first, again, other = (
        np.asarray(dataset.sample(jax.random.key(seed), 5).timesteps.obs)
        for seed in (0, 0, 1)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
