import threading
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import numpy as np
import pytest
import zoo
from dummies import (
    Dial,
    Episodes,
    Probe,
    ProbeState,
    corridor,
    demonstrations,
    flatten,
    publish,
    recordings,
)
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta.algorithms.wrappers.population import Population
from boonta.datasets.minari import Minari
from boonta.environments.wrappers import Vectorize
from boonta.podracers import anakin, quadinaros, sebulba
from boonta.podracers.podracer import Pit
from boonta.utils import mesh

NUM_ENVS, NUM_STEPS, ACTORS = 8, 3, 2


def on_anakin(algorithm=None, environment=None, **hooks):
    jax.set_mesh(mesh(2))
    environment = Vectorize(environment or Dial(), num_envs=NUM_ENVS)
    return anakin.Anakin(
        algorithm or Probe(), environment, rollout_length=NUM_STEPS, **hooks
    )


def on_sebulba(algorithm=None, environment=None, **hooks):
    environment = Vectorize(environment or Dial(), num_envs=NUM_ENVS)
    jax.set_mesh(mesh(ACTORS))
    return sebulba.Sebulba(
        algorithm or Probe(),
        environment,
        rollout_length=NUM_STEPS,
        **hooks,
    )


def on_quadinaros(algorithm=None, environment=None, dataset=None, **hooks):
    environment = Vectorize(environment or Dial(), num_envs=NUM_ENVS)
    dataset = dataset or Episodes(
        flatten(demonstrations(Dial(), jax.random.key(0), 16))
    )
    jax.set_mesh(mesh(2))
    return quadinaros.Quadinaros(
        algorithm or Probe(), environment, dataset, num_samples=16, **hooks
    )


ONLINE = [on_anakin, on_sebulba]
EVERY = [on_anakin, on_sebulba, on_quadinaros]


def environment_states(state):
    if hasattr(state, "actors"):
        return [actor.environment_state for actor in state.actors]
    return [state.environment_state]


class Turn(Pit):
    def __call__(self, key, state):
        setting = state.algorithm_state.version + 100.0
        return state.replace(
            environment_state=Vectorize(Dial(), NUM_ENVS).update(
                state.environment_state, key, setting=setting
            )
        )


@pytest.mark.parametrize("build", EVERY)
def test_train_runs_the_whole_updates_that_fit_in_num_steps(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    for _ in range(2):
        state, logs = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
        assert len(np.asarray(logs["probe/version"])) == 3
    assert float(state.algorithm_state.version) == 6.0


@pytest.mark.parametrize("build", EVERY)
def test_step_counts_the_samples_every_update_trains_on(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    assert int(state.step) == 3 * podracer.batch_size


@pytest.mark.parametrize("build", EVERY)
def test_train_rounds_a_step_budget_down_to_whole_updates(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    start = int(state.step)
    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size - 1)
    assert int(state.step) - start == 2 * podracer.batch_size


@pytest.mark.parametrize("build", EVERY)
def test_train_refuses_a_budget_below_one_update(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    with pytest.raises(ValueError, match="at least one update"):
        podracer.train(state, jax.random.key(1), podracer.batch_size - 1)


@pytest.mark.parametrize("build", EVERY)
def test_evaluate_refuses_a_budget_below_one_step_of_every_environment(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    width = podracer.environment.num_envs * podracer.environment.num_agents
    with pytest.raises(ValueError, match="at least one step"):
        podracer.evaluate(state, jax.random.key(1), width - 1)


@pytest.mark.parametrize("build", ONLINE)
def test_every_rollout_sees_the_setting_its_parameters_chose(build):
    podracer = build(pit=Turn())
    state = podracer.init(jax.random.key(0))
    _, logs = podracer.train(state, jax.random.key(1), 4 * podracer.batch_size)
    np.testing.assert_array_equal(
        np.asarray(logs["probe/setting"]), np.asarray(logs["probe/acted"]) + 100.0
    )


@pytest.mark.parametrize("build", EVERY)
def test_pit_fires_at_init_after_training_and_at_evaluate(build):
    podracer = build(pit=Turn())
    state = podracer.init(jax.random.key(0))
    for environment_state in environment_states(state):
        np.testing.assert_array_equal(np.asarray(environment_state.setting), 100.0)

    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    state, _ = podracer.evaluate(
        state,
        jax.random.key(2),
        2 * podracer.environment.num_envs * podracer.environment.num_agents,
    )
    for environment_state in environment_states(state):
        np.testing.assert_array_equal(np.asarray(environment_state.setting), 103.0)


class Counter(Pit):
    def init(self, key, state):
        return jnp.float32(0.0)

    def update(self, state, key, transitions, algorithm_state, aux=None):
        return state + 1.0

    def __call__(self, key, state):
        return state.replace(
            environment_state=Vectorize(Dial(), NUM_ENVS).update(
                state.environment_state, key, setting=state.pit_state + 100.0
            )
        )


@pytest.mark.parametrize("build", EVERY)
def test_the_pit_keeps_its_state_and_learns_once_per_update(build):
    podracer = build(pit=Counter())
    state = podracer.init(jax.random.key(0))
    assert float(state.pit_state) == 0.0
    for environment_state in environment_states(state):
        np.testing.assert_array_equal(np.asarray(environment_state.setting), 100.0)

    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    assert float(state.pit_state) == 3.0
    state, _ = podracer.evaluate(
        state,
        jax.random.key(2),
        2 * podracer.environment.num_envs * podracer.environment.num_agents,
    )
    for environment_state in environment_states(state):
        np.testing.assert_array_equal(np.asarray(environment_state.setting), 103.0)


@pytest.mark.parametrize("build", EVERY)
def test_the_pit_receives_update_aux(build):
    class AuxProbe(Probe):
        def update(self, state, key, trajectory):
            state, _ = super().update(state, key, trajectory)
            return state, {"seen": state.version}

    class AuxPit(Pit):
        def init(self, key, state):
            return jnp.float32(0.0)

        def update(self, state, key, trajectory, algorithm_state, aux=None):
            return state + aux["seen"]

    podracer = build(algorithm=AuxProbe(), pit=AuxPit())
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    podracer.close(state)
    assert float(state.pit_state) == 6.0


@pytest.mark.parametrize("build", EVERY)
def test_evaluation_is_greedy_and_leaves_the_parameters(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    evaluated, logs = podracer.evaluate(
        state,
        jax.random.key(2),
        5 * podracer.environment.num_envs * podracer.environment.num_agents,
    )

    np.testing.assert_array_equal(np.asarray(logs["probe/temperature"]), 0.0)
    assert float(evaluated.algorithm_state.version) == 2.0


@pytest.mark.parametrize("build", EVERY)
def test_evaluating_again_compiles_nothing(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    num_steps = 3 * podracer.environment.num_envs * podracer.environment.num_agents
    podracer.evaluate(state, jax.random.key(1), num_steps)
    compiled = []

    def record(event, duration, **kwargs):
        if event.startswith("/jax/core/compile/"):
            compiled.append(event)

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        podracer.evaluate(state, jax.random.key(2), num_steps)
    finally:
        jax.monitoring.unregister_event_duration_listener(record)
    assert not compiled


@pytest.mark.parametrize("build", ONLINE)
def test_training_samples_at_temperature_one(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    _, logs = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    np.testing.assert_array_equal(np.asarray(logs["probe/temperature"]), 1.0)


@pytest.mark.parametrize("build", EVERY)
def test_a_fixed_seed_reproduces_the_run(build):
    def run():
        podracer = build()
        state = podracer.init(jax.random.key(0))
        state, logs = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
        state, evaluation = podracer.evaluate(
            state,
            jax.random.key(2),
            3 * podracer.environment.num_envs * podracer.environment.num_agents,
        )
        return jax.device_get((state.algorithm_state, logs, evaluation))

    jax.tree.map(np.testing.assert_array_equal, run(), run())


@pytest.mark.parametrize("build", [on_anakin, on_quadinaros])
def test_environments_and_carries_shard_and_parameters_replicate(
    build, shards, assert_sharded, assert_replicated
):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    for _ in range(2):
        for leaf in jax.tree.leaves((state.environment_state, state.timestep.obs)):
            assert_sharded(leaf, mesh(2))
        assert_sharded(state.carry, mesh(2))
        assert_replicated(state.algorithm_state.version, mesh(2))
        first, second = shards(state.environment_state.noise)
        assert not np.array_equal(first, second)
        state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)


class Twin(Probe):
    def init(self, key, timestep):
        state, carry = super().init(key, timestep)
        return state.replace(step=state.version), carry


@pytest.mark.parametrize("build", [on_anakin, on_quadinaros])
def test_init_never_hands_train_one_buffer_twice(build):
    podracer = build(Twin())
    state = podracer.init(jax.random.key(0))
    pointers = [
        shard.data.unsafe_buffer_pointer()
        for leaf in jax.tree.leaves(state)
        for shard in leaf.addressable_shards
    ]
    assert len(pointers) == len(set(pointers))
    podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)


def test_sebulba_trains_on_every_actor_at_once():
    podracer = on_sebulba()
    state = podracer.init(jax.random.key(0))
    first, second = (np.asarray(states.noise) for states in environment_states(state))
    assert not np.array_equal(first, second)

    state, logs = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    np.testing.assert_array_equal(np.asarray(logs["probe/width"]), ACTORS * NUM_ENVS)
    assert podracer.batch_size == ACTORS * NUM_ENVS * NUM_STEPS


def test_sebulba_actors_keep_their_environments_and_carries():
    podracer = on_sebulba()
    state = podracer.init(jax.random.key(0))
    for _ in range(2):
        state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    for actor in state.actors:
        np.testing.assert_array_equal(
            np.asarray(actor.environment_state.clock), 4 * NUM_STEPS
        )
        np.testing.assert_array_equal(np.asarray(actor.carry), 4 * NUM_STEPS)


@pytest.mark.parametrize(
    "policy_lag, acted",
    [(0, [0, 1, 2, 3, 4]), (1, [0, 0, 1, 2, 3]), (2, [0, 0, 0, 1, 2])],
)
def test_sebulba_rollouts_are_exactly_policy_lag_updates_stale(policy_lag, acted):
    podracer = on_sebulba(policy_lag=policy_lag)
    state = podracer.init(jax.random.key(0))
    _, logs = podracer.train(state, jax.random.key(1), 5 * podracer.batch_size)
    np.testing.assert_array_equal(np.asarray(logs["probe/acted"]), acted)


@pytest.mark.parametrize(
    "policy_lag, acted",
    [(0, [0, 1, 2, 3, 4]), (1, [0, 0, 1, 2, 3]), (2, [0, 0, 0, 1, 2])],
)
def test_sebulba_keeps_its_policy_lag_across_train_calls(policy_lag, acted):
    podracer = on_sebulba(policy_lag=policy_lag)
    state = podracer.init(jax.random.key(0))
    played, lags = [], []
    for call in range(5):
        state, logs = podracer.train(state, jax.random.key(call), podracer.batch_size)
        played += np.asarray(logs["probe/acted"]).tolist()
        lags += np.asarray(logs["sebulba/policy_lag"]).tolist()
    podracer.close(state)
    assert played == acted
    assert lags == [update - version for update, version in enumerate(acted)]


def test_sebulba_trains_the_same_from_the_same_state_twice():
    podracer = on_sebulba()
    state = podracer.init(jax.random.key(0))
    first, first_logs = podracer.train(
        state, jax.random.key(1), 3 * podracer.batch_size
    )
    second, second_logs = podracer.train(
        state, jax.random.key(1), 3 * podracer.batch_size
    )
    podracer.close(second)
    np.testing.assert_array_equal(
        np.asarray(first_logs["probe/acted"]), np.asarray(second_logs["probe/acted"])
    )
    assert int(first.step) == int(second.step)


@struct.dataclass(frozen=True)
class RowsState:
    probe: ProbeState
    rows: jax.Array = struct.field(metadata={"partition_spec": P("data")})


class Rows(Probe):
    def __init__(self):
        self.seen = []

    def init(self, key, timestep):
        state, carry = super().init(key, timestep)
        num_envs, *_ = timestep.obs.shape
        return RowsState(state, jnp.zeros((num_envs,))), carry

    def step(self, state, carry, key, timestep, temperature=1.0):
        self.seen.append(state.rows)
        probe, carry, action, aux = super().step(
            state.probe, carry, key, timestep, temperature
        )
        return state.replace(probe=probe), carry, action, aux

    def update(self, state, key, trajectory):
        probe, aux = super().update(state.probe, key, trajectory)
        return state.replace(probe=probe), aux


def test_sebulba_keeps_per_environment_state_on_the_learner():
    algorithm = Rows()
    podracer = on_sebulba(algorithm)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    podracer.evaluate(state, jax.random.key(2), NUM_ENVS)
    podracer.close(state)

    assert algorithm.seen
    assert all(rows is None for rows in algorithm.seen)
    num_rows, *_ = state.algorithm_state.rows.shape
    assert num_rows == len(state.actors) * NUM_ENVS


def test_sebulba_refuses_a_negative_lag():
    with pytest.raises(ValueError, match="policy_lag"):
        on_sebulba(policy_lag=-1)


@pytest.mark.parametrize("policy_lag", [0, 1, 2])
def test_sebulba_surfaces_an_actor_failure_instead_of_hanging(policy_lag):
    class Exploding(Dial):
        def step(self, key, state, action):
            raise RuntimeError("actor exploded")

    podracer = on_sebulba(environment=Exploding(), policy_lag=policy_lag)
    state = podracer.init(jax.random.key(0))
    learner = jax.sharding.get_mesh()
    raised = []

    def train():
        try:
            with jax.set_mesh(learner):
                podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=train, daemon=True)
    thread.start()
    thread.join(timeout=60)

    assert not thread.is_alive(), "train deadlocked on a failing actor"
    error, *_ = raised
    assert "actor exploded" in str(error)


@pytest.mark.parametrize("build", ONLINE)
def test_the_learner_shards_what_the_algorithm_keeps_per_environment(build):
    podracer = build()
    state = podracer.init(jax.random.key(0))
    shards = [state.algorithm_state.version.sharding.spec]
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    shards += [state.algorithm_state.version.sharding.spec]
    assert shards == [P(), P()]


@pytest.mark.parametrize("build", EVERY)
def test_a_podracer_refuses_a_component_it_would_ignore(build):
    with pytest.raises(TypeError, match="curriculum"):
        build(curriculum=lambda state: state)


def test_sebulba_rejects_populations():
    with pytest.raises(AssertionError, match="Use anakin"):
        on_sebulba(algorithm=Population(Probe(), count=2))


class Ledger:
    def __init__(self, dataset):
        self.dataset = dataset
        self.length = dataset.length
        self.size = dataset.size
        self.requests = []
        self.closed = False

    def sample(self, key, num_samples):
        self.requests.append(num_samples)
        return self.dataset.sample(key, num_samples)

    def close(self):
        self.closed = True


def ledger():
    return Ledger(Episodes(flatten(demonstrations(Dial(), jax.random.key(0), 16))))


def test_quadinaros_loads_a_dataset_that_fits_once_and_closes_it():
    dataset = ledger()
    podracer = on_quadinaros(dataset=dataset)
    state = podracer.init(jax.random.key(0))
    for _ in range(3):
        state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    assert dataset.requests == [dataset.size]
    podracer.close(state)
    assert dataset.closed


def test_quadinaros_refreshes_its_buffer_before_training_past_each_buffers_worth():
    dataset = ledger()
    podracer = on_quadinaros(dataset=dataset, buffer_size=48)
    state = podracer.init(jax.random.key(0))
    first = np.asarray(state.buffer.timesteps.obs)
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    assert dataset.requests == [48]
    np.testing.assert_array_equal(np.asarray(state.buffer.timesteps.obs), first)
    state, _ = podracer.train(state, jax.random.key(2), 1 * podracer.batch_size)
    assert dataset.requests == [48, 48]
    assert not np.array_equal(np.asarray(state.buffer.timesteps.obs), first)
    state, _ = podracer.train(state, jax.random.key(3), 1 * podracer.batch_size)
    assert dataset.requests == [48, 48]


@pytest.mark.parametrize("batches_per_call", [1, 2, 3])
def test_quadinaros_refreshes_as_often_however_training_is_split(batches_per_call):
    dataset = ledger()
    podracer = on_quadinaros(dataset=dataset, buffer_size=48)
    state = podracer.init(jax.random.key(0))
    for call in range(6 // batches_per_call):
        state, _ = podracer.train(
            state, jax.random.key(call), batches_per_call * podracer.batch_size
        )
    assert len(dataset.requests) == 3


def test_quadinaros_sizes_its_buffer_to_split_evenly_over_the_devices():
    podracer = on_quadinaros(buffer_size=47)
    state = podracer.init(jax.random.key(0))
    _, rows, *_ = state.buffer.actions.shape
    assert rows == 46


def test_quadinaros_refuses_an_endless_dataset_without_a_buffer_size():
    dataset = ledger()
    dataset.size = None
    with pytest.raises(ValueError, match="buffer_size"):
        on_quadinaros(dataset=dataset)


def test_quadinaros_runs_num_updates_updates_per_batch():
    podracer = on_quadinaros(num_updates=3)
    assert podracer.batch_size == 3 * 16
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2 * podracer.batch_size)
    assert float(state.algorithm_state.version) == 6.0
    assert int(state.step) == 2 * 3 * 16


def test_quadinaros_pit_steers_the_data():
    class Steer(Pit):
        def __call__(self, key, state):
            obs = state.buffer.timesteps.obs.at[..., 1].set(
                state.algorithm_state.version
            )
            timesteps = state.buffer.timesteps.replace(obs=obs)
            return state.replace(buffer=state.buffer.replace(timesteps=timesteps))

    class Reader(Probe):
        def update(self, state, key, trajectory):
            lox.log({"reader/seen": jnp.mean(trajectory.observations[..., 1])})
            return super().update(state, key, trajectory)

    podracer = on_quadinaros(algorithm=Reader(), pit=Steer())
    state = podracer.init(jax.random.key(0))
    _, logs = podracer.train(state, jax.random.key(1), 3 * podracer.batch_size)
    np.testing.assert_array_equal(np.asarray(logs["reader/seen"]), [0.0, 1.0, 2.0])


def test_quadinaros_streams_a_buffer_of_episodes(tmp_path, monkeypatch):
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))
    dataset_id = publish(recordings(demonstrations(Dial(), jax.random.key(0), 8)))
    dataset = Minari(dataset_id)
    podracer = on_quadinaros(dataset=dataset, buffer_size=16)
    state = podracer.init(jax.random.key(0))
    for epoch in range(3):
        state, logs = podracer.train(
            state, jax.random.key(epoch), 2 * podracer.batch_size
        )
        assert len(np.asarray(logs["probe/version"])) == 2
    obs = state.buffer.timesteps.obs
    _, axis, *_ = obs.sharding.spec
    assert axis == "data"
    steps, rows, *rest = obs.shape
    assert {shard.data.shape for shard in obs.addressable_shards} == {
        (steps, rows // 2, *rest)
    }
    podracer.close(state)


def test_quadinaros_never_gathers_the_whole_dataset_onto_one_device():
    rows = 64
    podracer = on_quadinaros()
    state = podracer.init(jax.random.key(0))
    text = (
        type(podracer)
        .update.lower(podracer, state, jax.random.key(1), 4 * podracer.batch_size)
        .compile()
        .as_text()
    )

    assert f"f32[2,{rows},3]" not in text
    assert f"f32[2,{rows // 2},3]" in text
    assert not [line for line in text.splitlines() if "all-gather" in line]


def sharded_anakin(algorithm, environment, num_envs, num_steps, model=1):
    jax.set_mesh(mesh(4, model=model))
    return anakin.Anakin(algorithm, environment, rollout_length=num_steps)


def sharded_sebulba(algorithm, environment, num_envs, num_steps):
    jax.set_mesh(mesh(2))
    return sebulba.Sebulba(algorithm, environment, rollout_length=num_steps)


def sharded_quadinaros(
    algorithm, environment, dataset, num_samples, num_envs=16, model=1
):
    jax.set_mesh(mesh(4, model=model))
    return quadinaros.Quadinaros(
        algorithm, zoo.wrap(environment, num_envs), dataset, num_samples=num_samples
    )


def extractor(state, layer):
    return state.algorithm_state.params["params"]["feature_extractor"][
        "observation_extractor"
    ][layer]


def assert_same_parameters(replicated, sharded):
    for left, right in zip(
        jax.tree.leaves(replicated), jax.tree.leaves(sharded), strict=True
    ):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=1e-5)


def train_ppo(podracer, num_updates=2, feature_extractor=None):
    built = zoo.ppo(
        corridor(), num_envs=8, podracer=podracer, feature_extractor=feature_extractor
    )
    state, _ = built.train(
        built.init(jax.random.key(0)), jax.random.key(1), num_updates * built.batch_size
    )
    return state


@pytest.mark.parametrize("model", [1, 2, 4], ids=["fsdp", "fsdp-and-tensor", "tensor"])
def test_anakin_trains_the_same_with_its_parameters_and_moments_sharded(model):
    replicated = train_ppo(sharded_anakin)
    sharded = train_ppo(
        partial(sharded_anakin, model=model), feature_extractor=zoo.megatron()
    )

    data = 4 // model
    kernel = extractor(sharded, "layers_0")["kernel"]
    moment = sharded.algorithm_state.optimizer_state[1][0].mu["feature_extractor"][
        "observation_extractor"
    ]["layers_2"]["kernel"]
    assert kernel.addressable_shards[0].data.shape == (4 // data, 32 // model)
    assert moment.addressable_shards[0].data.shape == (32 // model, 32 // data)
    assert_same_parameters(
        replicated.algorithm_state.params, sharded.algorithm_state.params
    )


def test_sebulba_trains_the_same_with_its_learner_sharded():
    replicated = train_ppo(sharded_sebulba)
    sharded = train_ppo(sharded_sebulba, feature_extractor=zoo.megatron())

    assert extractor(sharded, "layers_0")["kernel"].addressable_shards[
        0
    ].data.shape == (2, 32)
    assert_same_parameters(
        replicated.algorithm_state.params, sharded.algorithm_state.params
    )


@pytest.mark.parametrize("model", [1, 2], ids=["fsdp", "fsdp-and-tensor"])
def test_quadinaros_trains_the_same_with_its_parameters_sharded(model, monkeypatch):
    def fit(feature_extractor=None, **shape):
        monkeypatch.setattr(zoo, "offline", partial(sharded_quadinaros, **shape))
        built = zoo.bc(corridor(), feature_extractor=feature_extractor)
        state, _ = built.train(
            built.init(jax.random.key(0)), jax.random.key(1), 2 * built.batch_size
        )
        return state

    replicated, sharded = fit(model=model), fit(zoo.megatron(), model=model)

    data = 4 // model
    assert extractor(sharded, "layers_0")["kernel"].addressable_shards[
        0
    ].data.shape == (4 // data, 32 // model)
    assert_same_parameters(
        replicated.algorithm_state.params, sharded.algorithm_state.params
    )


def test_labelled_parameters_leave_the_batch_dimension_to_the_environments():
    built = zoo.ppo(
        corridor(),
        num_envs=8,
        podracer=sharded_anakin,
        feature_extractor=zoo.megatron(),
    )
    state = built.init(jax.random.key(0))

    for leaf in jax.tree.leaves((state.timestep, state.environment_state)):
        assert zoo.shards_as(leaf, P("data"))


def test_a_label_that_cannot_split_a_dimension_evenly_is_refused():
    uneven = zoo.FeatureExtractor(
        observation_extractor=nn.Dense(
            6,
            kernel_init=nn.with_partitioning(
                nn.initializers.lecun_normal(), (None, "data")
            ),
        )
    )
    built = zoo.ppo(
        corridor(), num_envs=8, podracer=sharded_anakin, feature_extractor=uneven
    )
    with pytest.raises(ValueError, match="does not evenly divide the dimension size 6"):
        built.init(jax.random.key(0))
