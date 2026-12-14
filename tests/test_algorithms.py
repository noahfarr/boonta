import dataclasses
import math
import re
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import numpy as np
import optax
import pytest
import zoo
from dummies import (
    Team,
    corridor,
    demonstrations,
    match,
    reach,
    recall,
    recall_continuous,
    tallied,
)
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.algorithms.eggroll import EGGROLL
from boonta.algorithms.wrappers import RND
from boonta.algorithms.wrappers.population import Population
from boonta.environments.wrappers import ChunkAction
from boonta.networks import Categorical, SquashedGaussian
from boonta.networks.perturbations import (
    discover,
    estimate,
    perturb,
    sample,
    shift,
    vector_paths,
)
from boonta.target_estimators import generalized_advantage_estimator
from boonta.utils import remove_feature_axis
from hangar.recipes.eggroll_gymnax import mlp

LEARNERS = [
    pytest.param(zoo.ppo, corridor, 100, id="ppo-corridor"),
    pytest.param(
        zoo.ppo, lambda: ChunkAction(corridor(), 2), 100, id="ppo-corridor-in-chunks"
    ),
    pytest.param(zoo.ppo, reach, 100, id="ppo-reach"),
    pytest.param(zoo.magnet, corridor, 100, id="magnet-corridor"),
    pytest.param(zoo.magnet, reach, 100, id="magnet-reach"),
    pytest.param(zoo.grpo, corridor, 100, id="grpo-corridor"),
    pytest.param(zoo.flow_grpo, reach, 300, id="flow_grpo-reach"),
    pytest.param(zoo.pqn, corridor, 100, id="pqn-corridor"),
    pytest.param(zoo.dqn, corridor, 400, id="dqn-corridor"),
    pytest.param(zoo.sac, reach, 1000, id="sac-reach"),
    pytest.param(zoo.reppo, reach, 300, id="reppo-reach"),
    pytest.param(zoo.recurrent_ppo, recall, 100, id="recurrent_ppo-recall"),
    pytest.param(zoo.recurrent_grpo, recall, 100, id="recurrent_grpo-recall"),
    pytest.param(zoo.recurrent_pqn, recall, 100, id="recurrent_pqn-recall"),
    pytest.param(zoo.recurrent_dqn, recall, 400, id="recurrent_dqn-recall"),
    pytest.param(zoo.recurrent_sac, recall_continuous, 1000, id="recurrent_sac-recall"),
    pytest.param(zoo.bc, corridor, 200, id="bc-corridor"),
    pytest.param(zoo.iql, reach, 300, id="iql-reach"),
    pytest.param(zoo.recurrent_bc, recall, 200, id="recurrent_bc-recall"),
]


def team(environment):
    return lambda: Team(environment())


TEAMS = [
    pytest.param(zoo.ppo, team(match), 100, id="ppo-match"),
    pytest.param(zoo.magnet, team(match), 100, id="magnet-match"),
    pytest.param(zoo.recurrent_ppo, team(recall), 100, id="recurrent_ppo-recall"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment, num_updates", TEAMS)
def test_learns_with_several_agents_and_counts_each_of_their_steps(
    build, environment, num_updates
):
    environment = environment()
    podracer = build(environment)

    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), num_updates)
    assert int(state.step) == num_updates * podracer.batch_size
    assert podracer.batch_size % environment.num_agents == 0
    _, logs = podracer.evaluate(state, jax.random.key(2), 24)

    returns = np.asarray(logs["episode_statistics/episode_return"])
    assert np.nanmean(returns) >= environment.solved


@pytest.mark.slow
@pytest.mark.parametrize("build, environment, num_updates", LEARNERS)
def test_learns(build, environment, num_updates):
    environment = environment()
    podracer = build(environment)

    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), num_updates)
    _, logs = podracer.evaluate(state, jax.random.key(2), 24)
    podracer.close(state)

    returns = np.asarray(logs["episode_statistics/episode_return"])
    assert np.nanmean(returns) >= environment.solved


RECURRENT = [
    pytest.param(zoo.recurrent_ppo, recall, id="recurrent_ppo"),
    pytest.param(zoo.recurrent_grpo, recall, id="recurrent_grpo"),
    pytest.param(zoo.recurrent_pqn, recall, id="recurrent_pqn"),
    pytest.param(zoo.recurrent_dqn, recall, id="recurrent_dqn"),
    pytest.param(zoo.recurrent_sac, recall_continuous, id="recurrent_sac"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment", RECURRENT)
def test_every_recurrent_carry_shards_with_its_environments(build, environment):
    podracer = build(environment(), num_envs=8, podracer=partial(zoo.online, devices=4))
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 1)

    for leaf in jax.tree.leaves(state.carry):
        assert zoo.shards_as(leaf, P("data"))


def reference_advantages(reward, values, bootstrap, terminated, truncated, rho, c):
    gamma, gae_lambda = 0.9, 0.8
    advantages = np.zeros_like(values)
    advantage, next_value = np.zeros_like(bootstrap), bootstrap
    for index in reversed(range(len(values))):
        alive = (1.0 - terminated[index]) * (1.0 - truncated[index])
        delta = rho[index] * (
            reward[index]
            + gamma * (1.0 - terminated[index]) * next_value
            - values[index]
        )
        delta = delta * (1.0 - truncated[index])
        advantage = delta + gamma * gae_lambda * c[index] * alive * advantage
        advantages[index] = advantage
        next_value = values[index]
    return advantages


@pytest.mark.parametrize("weighted", [False, True], ids=["gae", "vtrace"])
def test_generalized_advantage_estimator_follows_the_recursion(weighted):
    generator = np.random.default_rng(0)
    shape = (6, 3)
    reward, values = generator.normal(size=shape), generator.normal(size=shape)
    bootstrap = generator.normal(size=shape[1:])
    terminated = generator.random(shape) < 0.2
    truncated = (generator.random(shape) < 0.2) & ~terminated
    rho, c = (
        generator.uniform(0.5, 1.5, shape) if weighted else np.ones(shape)
        for _ in range(2)
    )
    pad = lambda leaf: jnp.concatenate([jnp.zeros_like(leaf[:1]), leaf], axis=0)
    timesteps = Timestep(
        obs=jnp.zeros((shape[0] + 1, *shape[1:])),
        reward=pad(jnp.asarray(reward, jnp.float32)),
        terminated=pad(jnp.asarray(terminated)),
        truncated=pad(jnp.asarray(truncated)),
    )

    advantages, returns = generalized_advantage_estimator(
        Trajectory(timesteps=timesteps, actions=None, aux=None),
        jnp.asarray(values, jnp.float32),
        jnp.asarray(bootstrap, jnp.float32),
        0.9,
        0.8,
        rho=jnp.asarray(rho, jnp.float32),
        c=jnp.asarray(c, jnp.float32),
    )

    expected = reference_advantages(
        reward, values, bootstrap, terminated, truncated, rho, c
    )
    np.testing.assert_allclose(advantages, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(returns, expected + values, rtol=1e-5, atol=1e-6)


def test_generalized_advantage_estimator_accumulates_a_bf16_critic_in_fp32():
    shape = (4, 2)
    padded = (shape[0] + 1, *shape[1:])
    timesteps = Timestep(
        obs=jnp.zeros(padded),
        reward=jnp.ones(padded, jnp.bfloat16),
        terminated=jnp.zeros(padded, bool),
        truncated=jnp.zeros(padded, bool),
    )
    advantages, returns = generalized_advantage_estimator(
        Trajectory(timesteps=timesteps, actions=None, aux=None),
        jnp.ones(shape, jnp.bfloat16),
        jnp.ones(shape[1:], jnp.bfloat16),
        0.99,
        0.95,
    )
    assert advantages.dtype == returns.dtype == jnp.float32


COLLECTIVE = re.compile(r"(all-gather|all-reduce|collective-permute|all-to-all)\(")
SHAPE = re.compile(r"\[([0-9,]*)\]")

REPLAYS = [
    pytest.param(zoo.dqn, corridor, id="dqn"),
    pytest.param(zoo.sac, reach, id="sac"),
    pytest.param(zoo.recurrent_dqn, recall, id="recurrent_dqn"),
    pytest.param(zoo.recurrent_sac, recall_continuous, id="recurrent_sac"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment", REPLAYS)
def test_a_replay_buffer_shards_with_its_environments(build, environment):
    num_envs, devices = 8, 4
    podracer = build(
        environment(), num_envs=num_envs, podracer=partial(zoo.online, devices=devices)
    )
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 12)

    experience = state.algorithm_state.buffer_state.experience
    for leaf in jax.tree.leaves(experience):
        assert zoo.shards_as(leaf, P("data"))
    leaf, *_ = jax.tree.leaves(experience)
    _, time, *_ = leaf.shape

    text = (
        type(podracer)
        .train.lower(podracer, state, jax.random.key(1), 4)
        .compile()
        .as_text()
    )
    moved = [
        dimensions.split(",")
        for line in text.splitlines()
        if (collective := COLLECTIVE.search(line))
        for dimensions in SHAPE.findall(line[: collective.start()].split("=", 1)[-1])
    ]
    assert moved, "devices should exchange gradients"
    assert not [dimensions for dimensions in moved if str(time) in dimensions]


DATA_PARALLEL = [
    pytest.param(zoo.ppo, corridor, 3, id="ppo"),
    pytest.param(zoo.magnet, corridor, 3, id="magnet"),
    pytest.param(zoo.grpo, corridor, 3, id="grpo"),
    pytest.param(zoo.flow_grpo, reach, 3, id="flow_grpo"),
    pytest.param(zoo.pqn, corridor, 3, id="pqn"),
    pytest.param(zoo.reppo, reach, 3, id="reppo"),
    pytest.param(zoo.recurrent_ppo, recall, 3, id="recurrent_ppo"),
    pytest.param(zoo.recurrent_grpo, recall, 3, id="recurrent_grpo"),
    pytest.param(zoo.recurrent_pqn, recall, 3, id="recurrent_pqn"),
    pytest.param(zoo.dqn, corridor, 10, id="dqn"),
    pytest.param(zoo.sac, reach, 10, id="sac"),
    pytest.param(zoo.recurrent_dqn, recall, 10, id="recurrent_dqn"),
    pytest.param(zoo.recurrent_sac, recall_continuous, 10, id="recurrent_sac"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment, num_updates", DATA_PARALLEL)
def test_every_device_learns_from_its_share_of_the_batch(
    build, environment, num_updates
):
    work, learned = [], []
    for devices in (1, 4):
        jax.set_mesh(None)
        podracer = build(
            environment(), num_envs=32, podracer=partial(zoo.online, devices=devices)
        )
        state = podracer.init(jax.random.key(0))
        train = (
            type(podracer)
            .train.lower(podracer, state, jax.random.key(1), num_updates)
            .compile()
        )
        cost = train.cost_analysis()
        work.append((cost[0] if isinstance(cost, list) else cost)["flops"])
        state, _ = train(state, jax.random.key(1))
        learned.append(
            [
                np.asarray(leaf)
                for leaf in jax.tree.leaves(state.algorithm_state)
                if jnp.issubdtype(leaf.dtype, jnp.floating)
            ]
        )

    assert work[1] < work[0] / 3
    for one, four in zip(*learned):
        np.testing.assert_allclose(one, four, atol=1e-5)


def rollout(environment, boundary, perturbed, num_steps=4, num_envs=4):
    shape = environment.observation_space().shape
    space = environment.action_space()
    obs = jax.random.normal(jax.random.key(0), (num_steps + 1, num_envs, *shape))
    reward = jnp.broadcast_to(1.0 + jnp.arange(num_envs) / 2, (num_steps, num_envs))
    if perturbed:
        obs = obs.at[3:].set(-obs[3:])
        reward = reward.at[2:].set(50.0)
    action = jnp.zeros((num_steps, num_envs, *space.shape), space.dtype)
    flags = jnp.zeros((num_steps, num_envs), bool)
    terminated = flags.at[1].set(boundary == "terminated")
    truncated = flags.at[1].set(boundary == "truncated")
    return Trajectory(
        timesteps=Timestep(
            obs=obs,
            reward=jnp.concatenate([jnp.zeros_like(reward[:1]), reward]),
            terminated=jnp.concatenate([jnp.ones_like(flags[:1]), terminated]),
            truncated=jnp.concatenate([flags[:1], truncated]),
        ),
        actions=action,
        aux={
            "log_prob": jnp.full((num_steps, num_envs), -0.7),
            "value": jnp.zeros((num_steps, num_envs)),
        },
    )


def targets(build, environment, key, boundary, perturbed):
    seen = {}

    def store(obs, values):
        seen.update(zip(np.asarray(obs).ravel().tolist(), np.asarray(values).ravel()))

    def record(observations, aux, **kwargs):
        jax.debug.callback(store, observations[..., 0], aux[key])
        return 0.0

    algorithm = build(
        environment, num_envs=4, optimizer=optax.sgd(0.0), auxiliary_losses=(record,)
    ).algorithm
    trajectory = rollout(environment, boundary, perturbed)
    first = jax.tree.map(lambda leaf: leaf[0], trajectory.timesteps)
    state, carry = algorithm.init(jax.random.key(1), first)
    trajectory = trajectory.replace(initial_carry=carry, carry=carry)
    jax.block_until_ready(algorithm.update(state, jax.random.key(2), trajectory))
    jax.effects_barrier()
    trained = 2 if boundary == "terminated" else 1
    before = np.asarray(trajectory.observations[:trained, ..., 0]).ravel().tolist()
    return np.array([seen[obs] for obs in before])


BOUNDED = [
    pytest.param(zoo.ppo, corridor, "advantages", id="ppo"),
    pytest.param(zoo.magnet, corridor, "advantages", id="magnet"),
    pytest.param(zoo.grpo, corridor, "advantages", id="grpo"),
    pytest.param(zoo.reppo, reach, "target_values", id="reppo"),
    pytest.param(zoo.recurrent_ppo, corridor, "advantages", id="recurrent_ppo"),
    pytest.param(zoo.recurrent_grpo, corridor, "advantages", id="recurrent_grpo"),
]


@pytest.mark.parametrize("boundary", ["terminated", "truncated"])
@pytest.mark.parametrize("build, environment, key", BOUNDED)
def test_targets_never_look_past_an_episode_boundary(build, environment, key, boundary):
    calm = targets(build, environment(), key, boundary, perturbed=False)
    shifted = targets(build, environment(), key, boundary, perturbed=True)
    assert np.abs(calm).max() > 0
    np.testing.assert_allclose(calm, shifted, rtol=1e-6)


@pytest.mark.parametrize(
    "weight, moves", [(0.0, False), (1.0, True)], ids=["zero", "one"]
)
def test_recurrent_bc_learns_only_from_weighted_steps(weight, moves):
    environment = recall()
    algorithm = zoo.recurrent_bc(environment).algorithm
    episodes = jax.tree.map(
        lambda leaf: jnp.swapaxes(leaf, 0, 1),
        demonstrations(environment, jax.random.key(0), 32),
    )
    batch = episodes.replace(aux={"weight": jnp.full(episodes.rewards.shape, weight)})
    state, _ = algorithm.init(
        jax.random.key(1), jax.tree.map(lambda leaf: leaf[0], batch.timesteps)
    )
    updated = algorithm.update(state, jax.random.key(2), batch)

    changed = [
        not np.array_equal(before, after)
        for before, after in zip(
            jax.tree.leaves(state.params), jax.tree.leaves(updated.params)
        )
    ]
    assert any(changed) == moves


def log_prob_gap(actions, aux, dist, **kwargs):
    return jnp.abs(dist.log_prob(actions) - aux["log_prob"])


def denoising_log_prob_gap(log_prob, old_log_prob, **kwargs):
    return jnp.abs(log_prob - old_log_prob)


def q_value_gap(aux, q_values, **kwargs):
    return jnp.abs(q_values - aux["q_values"])


@pytest.fixture
def gaps():
    recorded = []

    def record(gap):
        def loss(**kwargs):
            jax.debug.callback(
                lambda value: recorded.append(float(value)), gap(**kwargs).max()
            )
            return 0.0

        return loss

    yield recorded, record
    jax.effects_barrier()


PODRACERS = [
    pytest.param(partial(zoo.online, devices=2), id="anakin"),
    pytest.param(zoo.asynchronous, id="sebulba"),
]

REPLAYERS = [
    pytest.param(zoo.ppo, corridor, log_prob_gap, id="ppo"),
    pytest.param(zoo.magnet, corridor, log_prob_gap, id="magnet"),
    pytest.param(zoo.grpo, corridor, log_prob_gap, id="grpo"),
    pytest.param(zoo.flow_grpo, reach, denoising_log_prob_gap, id="flow_grpo"),
    pytest.param(zoo.pqn, corridor, q_value_gap, id="pqn"),
    pytest.param(zoo.recurrent_ppo, recall, log_prob_gap, id="recurrent_ppo"),
    pytest.param(zoo.recurrent_grpo, recall, log_prob_gap, id="recurrent_grpo"),
    pytest.param(zoo.recurrent_pqn, recall, q_value_gap, id="recurrent_pqn"),
]


def replay(gaps, build, **kwargs):
    recorded, record = gaps
    podracer = build(
        num_envs=8,
        num_steps=4,
        optimizer=optax.sgd(0.0),
        auxiliary_losses=(record,),
        **kwargs,
    )
    state = podracer.init(jax.random.key(0))
    for epoch in range(2):
        state, _ = podracer.train(state, jax.random.key(epoch + 1), 3)
    jax.effects_barrier()
    return recorded


@pytest.mark.slow
@pytest.mark.parametrize("podracer", PODRACERS)
@pytest.mark.parametrize("build, environment, gap", REPLAYERS)
def test_every_update_replays_what_its_rollout_acted_on(
    gaps, build, environment, gap, podracer
):
    recorded, record = gaps
    recorded = replay(
        (recorded, record(gap)), partial(build, environment()), podracer=podracer
    )
    assert recorded
    np.testing.assert_allclose(recorded, 0.0, atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("torso", zoo.TORSOS.values(), ids=zoo.TORSOS)
def test_every_torso_replays_what_it_acted_on(gaps, torso):
    recorded, record = gaps
    recorded = replay(
        (recorded, record(log_prob_gap)),
        partial(zoo.recurrent_ppo, recall()),
        podracer=partial(zoo.online, devices=2),
        torso=torso(),
    )
    assert recorded
    np.testing.assert_allclose(recorded, 0.0, atol=1e-5)


def populated(algorithm, *args):
    return zoo.online(Population(algorithm=algorithm, count=2), *args)


STATEFUL = [
    pytest.param(zoo.ppo, corridor, 1, id="ppo"),
    pytest.param(zoo.magnet, corridor, 1, id="magnet"),
    pytest.param(zoo.grpo, corridor, 1, id="grpo"),
    pytest.param(zoo.pqn, corridor, 1, id="pqn"),
    pytest.param(zoo.dqn, corridor, 10, id="dqn"),
    pytest.param(zoo.sac, reach, 10, id="sac"),
    pytest.param(zoo.reppo, reach, 1, id="reppo"),
    pytest.param(zoo.recurrent_ppo, recall, 1, id="recurrent_ppo"),
    pytest.param(zoo.recurrent_grpo, recall, 1, id="recurrent_grpo"),
    pytest.param(zoo.recurrent_pqn, recall, 1, id="recurrent_pqn"),
    pytest.param(zoo.recurrent_dqn, recall, 10, id="recurrent_dqn"),
    pytest.param(zoo.recurrent_sac, recall_continuous, 10, id="recurrent_sac"),
    pytest.param(zoo.bc, corridor, 1, id="bc"),
    pytest.param(zoo.iql, reach, 1, id="iql"),
    pytest.param(zoo.recurrent_bc, recall, 1, id="recurrent_bc"),
    pytest.param(
        partial(zoo.ppo, podracer=populated), corridor, 1, id="population-ppo"
    ),
    pytest.param(
        partial(zoo.recurrent_ppo, podracer=populated),
        recall,
        1,
        id="population-recurrent_ppo",
    ),
]


def trained(algorithm_state):
    if hasattr(algorithm_state, "algorithm_states"):
        yield from trained(algorithm_state.algorithm_states)
        return
    if "algorithm_state" in {
        field.name for field in dataclasses.fields(algorithm_state)
    }:
        yield from trained(algorithm_state.algorithm_state)
        return
    names = {field.name for field in dataclasses.fields(algorithm_state)}
    for name in sorted(names):
        optimized = name.removesuffix("params") + "optimizer_state" in names
        if name == "params" or (name.endswith("_params") and optimized):
            yield name, getattr(algorithm_state, name)


def counts(algorithm_state):
    return [
        count
        for _, variables in trained(algorithm_state)
        for leaf in jax.tree.leaves(variables["counts"])
        for count in np.ravel(np.asarray(leaf))
    ]


def paths(tree):
    return [
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_leaves_with_path(tree)
    ]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment, num_updates", STATEFUL)
def test_every_algorithm_carries_what_its_layers_write_during_the_update(
    build, environment, num_updates, monkeypatch
):
    monkeypatch.setattr(zoo, "FeatureExtractor", tallied(zoo.FeatureExtractor))
    monkeypatch.setattr(zoo, "Parameter", tallied(zoo.Parameter))
    podracer = build(environment())
    initial = podracer.init(jax.random.key(0))
    assert all(int(count) == 0 for count in counts(initial.algorithm_state))

    state, _ = podracer.train(initial, jax.random.key(1), num_updates)
    advanced = counts(state.algorithm_state)
    assert advanced
    assert all(int(count) > 0 for count in advanced)
    assert not [
        path for path in paths(state.algorithm_state) if "intermediates" in path
    ]
    assert jax.tree.structure(state.algorithm_state) == jax.tree.structure(
        initial.algorithm_state
    )
    assert not [
        path
        for path in paths(state.algorithm_state)
        if "optimizer_state" in path and "counts" in path
    ]

    stepped, *_ = podracer.algorithm.step(
        state.algorithm_state, state.carry, jax.random.key(2), state.timestep
    )
    evaluated, _ = podracer.evaluate(state, jax.random.key(3), 8)
    for after in (stepped, evaluated.algorithm_state):
        for before, now in zip(advanced, counts(after), strict=True):
            np.testing.assert_array_equal(before, now)


def test_the_tail_of_a_rollout_bootstraps_the_value_the_next_step_would_have_seen():
    podracer = zoo.recurrent_ppo(recall())
    algorithm = podracer.algorithm
    state = jax.sharding.reshard(podracer.init(jax.random.key(0)), P())
    keys = jax.random.split(jax.random.key(1), podracer.rollout_length)
    after, (timesteps, actions, aux) = jax.lax.scan(
        partial(podracer.rollout, temperature=1.0), state, keys
    )
    trajectory = Trajectory(
        timesteps=jax.tree.map(
            lambda steps, last: jnp.concatenate([steps, last[None]]),
            timesteps,
            after.timestep,
        ),
        actions=actions,
        aux=aux,
        initial_carry=state.carry,
        carry=after.carry,
    )

    sequence = trajectory.timestep.to_sequence()
    _, (_, values) = algorithm.network.apply(
        after.algorithm_state.params,
        sequence.obs,
        done=sequence.done,
        carry=trajectory.carry,
        temperature=1.0,
    )
    _, _, _, aux = algorithm.step(
        after.algorithm_state, after.carry, jax.random.key(2), after.timestep, 1.0
    )

    np.testing.assert_allclose(
        np.asarray(remove_feature_axis(values)[:, -1], np.float32),
        np.asarray(aux["value"], np.float32),
        atol=1e-2,
    )


class Attention(nn.Module):
    @nn.compact
    def __call__(self, x):
        heads = nn.DenseGeneral((2, 3), name="query")(x)
        heads = nn.LayerNorm(name="norm")(heads)
        return nn.DenseGeneral(4, axis=(-2, -1), name="out")(jnp.tanh(heads))


class Guided(nn.Module):
    @nn.compact
    def __call__(self, x):
        both = nn.Dense(2)(jnp.concatenate([x, 2 * x]))
        conditional, unconditional = jnp.split(both, 2)
        return unconditional + 1.5 * (conditional - unconditional)


class Scanned(nn.Module):
    @nn.compact
    def __call__(self, x):
        layer = nn.scan(
            lambda module, carry, _: (module(carry), None),
            variable_axes={"params": 0},
            split_rngs={"params": True},
            length=2,
        )
        x, _ = layer(nn.Dense(3), x, None)
        return x


def eggroll_setup(network, x, pairs, rank, key=2, epoch=0):
    params = network.init(jax.random.key(1), x)["params"]
    layers = discover(network, {"params": params}, x)
    vectors = vector_paths(params)
    directions = sample(
        jax.random.key(key), params, layers, vectors, pairs, rank, epoch
    )
    return params, layers, directions


def eggroll_members(network, params, layers, directions, sigma, x):
    def member(directions, sign, x):
        with nn.intercept_methods(perturb(layers, directions, sign * sigma)):
            return network.apply({"params": shift(params, directions, sign * sigma)}, x)

    return jax.vmap(jax.vmap(member, in_axes=(None, 0, 0)), in_axes=(0, None, 0))(
        directions, jnp.array([1.0, -1.0]), x
    )


def official_eggroll(params, noise_key, in_ndims, pairs, rank, sigma, epoch=0):
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    keys = jax.random.split(noise_key, len(leaves))
    members = []
    for member in range(2 * pairs):
        pair, sign = member // 2, 1.0 if member % 2 == 0 else -1.0
        moved = []
        for (path, leaf), key in zip(leaves, keys):
            names = tuple(entry.key for entry in path)
            key = jax.random.fold_in(jax.random.fold_in(key, epoch), pair)
            if names[-1] == "kernel":
                n_in_axes = in_ndims[names[:-1]]
                n_in = math.prod(leaf.shape[:n_in_axes])
                n_out = math.prod(leaf.shape[n_in_axes:])
                draw = jax.random.normal(key, (n_out + n_in, rank), leaf.dtype)
                b, a = draw[:n_out], draw[n_out:]
                noise = (sigma / math.sqrt(rank)) * a @ b.T
                moved.append(leaf + sign * noise.reshape(leaf.shape))
            elif leaf.ndim <= 1:
                moved.append(
                    leaf + sign * sigma * jax.random.normal(key, leaf.shape, leaf.dtype)
                )
            else:
                moved.append(leaf)
        members.append(jax.tree.unflatten(jax.tree.structure(params), moved))
    return members


@pytest.mark.parametrize(
    "network, features",
    [(mlp((5, 2)), 3), (Attention(), 4), (Guided(), 3)],
    ids=["dense", "dense_general", "guided"],
)
def test_each_member_plays_the_official_perturbed_weights(network, features):
    pairs, rank, sigma, epoch = 2, 2, 0.3, 3
    x = jax.random.normal(jax.random.key(0), (pairs, 2, 5, features))
    params, layers, directions = eggroll_setup(
        network, x[0, 0], pairs, rank, epoch=epoch
    )
    in_ndims = {layer.path: layer.in_ndim for layer in layers}

    outputs = jax.jit(lambda *args: eggroll_members(network, params, layers, *args))(
        directions, sigma, x
    )

    official = official_eggroll(
        params, jax.random.key(2), in_ndims, pairs, rank, sigma, epoch
    )
    for member, member_params in enumerate(official):
        pair, side = divmod(member, 2)
        expected = network.apply({"params": member_params}, x[pair, side])
        np.testing.assert_allclose(outputs[pair, side], expected, atol=1e-5)


def test_update_matches_the_official_eggroll_update():
    algorithm = EGGROLL(
        Categorical(mlp((3, 2))), optax.sgd(0.5), population_size=4, rank=2, sigma=0.2
    )
    obs = jnp.arange(24, dtype=jnp.float32).reshape(8, 3) / 24
    state, _ = algorithm.init(jax.random.key(0), Timestep(obs=obs, reward=jnp.zeros(8)))

    raw = jnp.array([4.0, 2.0, 1.0, 3.0])
    done = jnp.array([[False] * 8, [True] * 8, [False] * 8])
    timesteps = Timestep(
        obs=None,
        reward=jnp.stack((jnp.zeros(8), jnp.repeat(raw, 2), jnp.arange(8) * 100.0)),
        terminated=done,
        truncated=jnp.zeros_like(done),
    )
    updated, _ = jax.jit(lox.spool(algorithm.update))(
        state,
        jax.random.key(1),
        Trajectory(timesteps=timesteps, actions=None, aux=None),
    )

    z = (raw - raw.mean()) / jnp.sqrt(raw.var() + 1e-5)
    in_ndims = {layer.path: layer.in_ndim for layer in state.layers}
    members = official_eggroll(
        state.params, state.noise_key, in_ndims, 2, algorithm.rank, algorithm.sigma
    )
    noises = [jax.tree.map(jnp.subtract, m, state.params) for m in members]
    gradient = jax.tree.map(
        lambda *n: -math.sqrt(4) * jnp.tensordot(z, jnp.stack(n), axes=1) / 4, *noises
    )
    expected = jax.tree.map(lambda p, g: p - 0.5 * g, state.params, gradient)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6),
        updated.params,
        expected,
    )
    assert updated.generation == 1


@pytest.mark.parametrize("noise_reuse, same", [(0, True), (2, True), (1, False)])
def test_noise_reuse_holds_directions_for_that_many_generations(noise_reuse, same):
    algorithm = EGGROLL(
        Categorical(mlp((2,))),
        optax.sgd(1.0),
        population_size=2,
        noise_reuse=noise_reuse,
    )
    timestep = Timestep(obs=jnp.ones((2, 3)), reward=jnp.zeros(2))
    state, _ = algorithm.init(jax.random.key(0), timestep)
    first = algorithm.directions(state)
    second = algorithm.directions(state.replace(generation=state.generation + 1))
    assert (
        np.allclose(first.outputs[("layers_1",)], second.outputs[("layers_1",)]) == same
    )


def test_discover_finds_every_dense_layer_and_filters_by_path():
    network = nn.Sequential([mlp((4, 4)), Attention()])
    x = jnp.ones((2, 3))
    variables = network.init(jax.random.key(0), x)

    paths = ["/".join(layer.path) for layer in discover(network, variables, x)]
    assert paths == [
        "layers_0/layers_1",
        "layers_0/layers_3",
        "layers_1/out",
        "layers_1/query",
    ]
    included = discover(network, variables, x, include="query|out", exclude="out")
    assert ["/".join(layer.path) for layer in included] == ["layers_1/query"]
    in_ndims = [
        layer.in_ndim for layer in discover(network, variables, x, include="^layers_1/")
    ]
    assert in_ndims == [2, 1]
    assert vector_paths(variables["params"], include="norm") == (
        ("layers_1", "norm", "bias"),
        ("layers_1", "norm", "scale"),
    )


def test_discover_refuses_kernels_stacked_by_a_lifted_transform():
    network = Scanned()
    x = jnp.ones((2, 3))
    variables = network.init(jax.random.key(0), x)
    with pytest.raises(ValueError, match="stacked"):
        discover(network, variables, x)


def test_estimate_is_shaped_like_params_with_zeros_outside_the_perturbed_leaves():
    network = mlp((4, 2))
    x = jnp.ones((2, 3))
    params = network.init(jax.random.key(0), x)["params"]
    layers = discover(network, {"params": params}, x, exclude="layers_3")
    vectors = vector_paths(params, exclude="layers_3")
    directions = sample(jax.random.key(1), params, layers, vectors, 3, 1)

    gradients = estimate(params, directions, jnp.ones(3))

    assert jax.tree.structure(gradients) == jax.tree.structure(params)
    assert not np.any(gradients["layers_3"]["kernel"])
    assert not np.any(gradients["layers_3"]["bias"])
    assert np.any(gradients["layers_1"]["kernel"])
    assert np.any(gradients["layers_1"]["bias"])


def test_mirrored_estimate_is_unbiased_for_a_linear_objective():
    network = nn.Dense(2)
    pairs, sigma = 200_000, 0.1
    x = jnp.array([[1.0, -2.0, 0.5]])
    readout = jnp.array([0.7, -1.3])
    params, layers, directions = eggroll_setup(network, x, pairs, 1)

    batch = jnp.broadcast_to(x, (pairs, 2, *x.shape))
    fitness = (
        eggroll_members(network, params, layers, directions, sigma, batch) @ readout
    ).sum(-1)
    weights = (fitness[:, 0] - fitness[:, 1]) / (2 * sigma * pairs)
    gradient = estimate(params, directions, weights)

    np.testing.assert_allclose(gradient["kernel"], x.T * readout, atol=0.05)
    np.testing.assert_allclose(gradient["bias"], readout, atol=0.05)


@pytest.mark.parametrize(
    "head", [Categorical, SquashedGaussian], ids=["discrete", "continuous"]
)
def test_at_temperature_zero_eggroll_plays_the_unperturbed_greedy_policy(head):
    network = mlp((5, 4))
    algorithm = EGGROLL(
        head(network), optax.sgd(1.0), population_size=4, temperature=1.0
    )
    obs = jax.random.normal(jax.random.key(1), (8, 3))
    timestep = Timestep(obs=obs, reward=jnp.zeros(8))
    state, carry = algorithm.init(jax.random.key(0), timestep)
    step = jax.jit(algorithm.step)

    _, _, greedy, _ = step(state, carry, jax.random.key(2), timestep, 0.0)
    outputs = network.apply({"params": state.params}, obs)
    expected = outputs.argmax(-1) if head is Categorical else jnp.tanh(outputs[..., :2])
    np.testing.assert_allclose(greedy, expected, atol=1e-6)

    _, _, explored, _ = step(state, carry, jax.random.key(2), timestep, 1.0)
    assert not np.allclose(explored, greedy)


def test_pretrained_params_are_the_starting_point():
    network = mlp((4, 2))
    obs = jnp.ones((4, 3))
    params = network.init(jax.random.key(7), obs)["params"]
    algorithm = EGGROLL(
        Categorical(network), optax.sgd(1.0), population_size=2, params=params
    )
    state, _ = algorithm.init(jax.random.key(0), Timestep(obs=obs, reward=jnp.zeros(4)))
    jax.tree.map(np.testing.assert_array_equal, state.params, params)


GAMMA = 0.99
LAMBDA = 0.95


@struct.dataclass
class ToyState:
    step: jnp.ndarray
    params: jnp.ndarray


@dataclasses.dataclass
class Toy:
    record: list = None
    seen: list = None
    advantage_estimator: callable = generalized_advantage_estimator

    def init(self, key, timestep):
        return ToyState(step=jnp.array(0), params=jnp.zeros(2)), None

    def step(self, state, carry, key, timestep, temperature=1.0):
        envs, *_ = timestep.reward.shape
        return state, carry, jnp.zeros(envs, jnp.int32), {}

    def update(self, state, key, trajectory):
        steps, envs = trajectory.rewards.shape
        if self.seen is not None:
            self.seen.append(state.step)
        self.record.append(
            self.advantage_estimator(
                trajectory, jnp.zeros((steps, envs)), jnp.zeros(envs), GAMMA, LAMBDA
            )
        )
        return state.replace(step=state.step + 1)


class Embed(nn.Module):
    width: int = 4

    @nn.compact
    def __call__(self, obs):
        return nn.Dense(self.width)(obs)


class Scalar(nn.Module):
    @nn.compact
    def __call__(self, obs):
        return nn.Dense(1)(obs)


def frame(envs, obs):
    zeros = jnp.zeros(envs)
    return Timestep(
        obs=obs,
        reward=zeros,
        terminated=jnp.zeros(envs, bool),
        truncated=jnp.zeros(envs, bool),
        info={},
    )


def rnd_rollout(steps, envs, obs, reward, terminated=None):
    zeros = jnp.zeros((steps + 1, envs), bool)
    pad = lambda leaf: jnp.concatenate([leaf[:1], leaf], axis=0)
    reward = jnp.asarray(reward, jnp.float32)
    terminated = (
        zeros
        if terminated is None
        else jnp.concatenate([jnp.zeros((1, envs), bool), terminated], axis=0)
    )
    timesteps = Timestep(
        obs=pad(obs),
        reward=jnp.concatenate([jnp.zeros((1, envs), jnp.float32), reward], axis=0),
        terminated=terminated,
        truncated=zeros,
        info={},
    )
    return Trajectory(
        timesteps=timesteps,
        actions=jnp.zeros((steps, envs), jnp.int32),
        aux={"value": jnp.zeros((steps, envs))},
    )


def rnd_build(record, coefficient=1.0, proportion=1.0, epochs=1, num_minibatches=1):
    return RND(
        algorithm=Toy(record=record),
        random_network=Embed(),
        predictor_network=Embed(),
        critic_network=Scalar(),
        optimizer=optax.sgd(1e-2),
        intrinsic_coefficient=coefficient,
        update_proportion=proportion,
        update_epochs=epochs,
        num_minibatches=num_minibatches,
    )


def sighted(state, trajectory):
    return state.obs_normalizer.absorb(trajectory.next_observations, axis=(0, 1))


def errors_of(env, state, trajectory):
    return env.distillation_error(
        state.random_network_params,
        state.predictor_params,
        trajectory.next_observations,
        sighted(state, trajectory),
    )


def moved(before, after):
    return any(
        bool(jnp.any(a != b))
        for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after))
    )


def test_target_and_predictor_start_apart_so_the_error_is_positive():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    transitions = rnd_rollout(2, 3, obs, jnp.zeros((2, 3)))
    state, _ = env.init(key, frame(3, obs[0]))
    assert float(jnp.mean(errors_of(env, state, transitions))) > 0.0


def test_the_bonus_reaches_the_actor_through_the_advantage():
    record = []
    env = rnd_build(record)
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    advantages, _ = record[0]
    assert bool(jnp.any(advantages != 0.0))


def test_the_extrinsic_critic_target_never_sees_the_bonus():
    record = []
    env = rnd_build(record)
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    _, returns = record[0]
    assert returns == pytest.approx(jnp.zeros((2, 3)), abs=1e-6)


def test_zero_coefficient_leaves_the_advantage_untouched():
    record = []
    env = rnd_build(record, coefficient=0.0)
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    transitions = rnd_rollout(2, 3, obs, jnp.full((2, 3), 0.5))
    state, _ = env.init(key, frame(3, obs[0]))
    env.update(state, key, transitions)
    advantages, _ = record[0]
    plain, _ = generalized_advantage_estimator(
        transitions, jnp.zeros((2, 3)), jnp.zeros(3), GAMMA, LAMBDA
    )
    assert advantages == pytest.approx(plain, abs=1e-6)


def test_updating_does_not_rewire_the_wrapped_algorithm():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    assert env.algorithm.advantage_estimator is generalized_advantage_estimator


def test_no_bonus_is_paid_for_a_state_the_reset_handed_over():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 3, 4))
    terminated = jnp.zeros((4, 3), bool).at[1].set(True)
    transitions = rnd_rollout(4, 3, obs, jnp.zeros((4, 3)), terminated)
    state, _ = env.init(key, frame(3, obs[0]))
    bonus = env.intrinsic_reward(state, transitions, errors_of(env, state, transitions))
    assert bonus[1] == pytest.approx(jnp.zeros(3), abs=1e-8)
    assert bool(jnp.all(bonus[0] > 0.0))
    assert bool(jnp.all(bonus[2] > 0.0))


def test_the_predictor_still_trains_on_the_states_it_is_not_paid_for():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 3, 4))
    transitions = rnd_rollout(4, 3, obs, jnp.zeros((4, 3)), jnp.ones((4, 3), bool))
    state, _ = env.init(key, frame(3, obs[0]))
    bonus = env.intrinsic_reward(state, transitions, errors_of(env, state, transitions))
    after = env.update(state, key, transitions)
    assert bool(jnp.all(bonus == 0.0))
    assert moved(state.predictor_params, after.predictor_params)


def test_the_intrinsic_advantage_ignores_termination():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 3, 4))
    terminated = jnp.zeros((4, 3), bool).at[1].set(True)
    transitions = rnd_rollout(4, 3, obs, jnp.zeros((4, 3)), terminated)
    state, _ = env.init(key, frame(3, obs[0]))
    sight = sighted(state, transitions)
    bonus = jnp.ones((4, 3))
    values = env.intrinsic_value(state.critic_params, transitions.observations, sight)
    bootstrap = env.intrinsic_value(
        state.critic_params, transitions.next_observations, sight
    )[-1]
    intrinsic, _ = env.intrinsic_advantage_estimator(bonus, values, bootstrap)

    def gae(terminated):
        timesteps = transitions.timesteps.replace(
            reward=jnp.concatenate([jnp.zeros((1, 3)), bonus], axis=0),
            terminated=jnp.concatenate([jnp.zeros((1, 3), bool), terminated], axis=0),
        )
        return generalized_advantage_estimator(
            transitions.replace(timesteps=timesteps),
            values,
            bootstrap,
            env.intrinsic_gamma,
            env.intrinsic_lambda,
        )[0]

    flat = gae(jnp.zeros((4, 3), bool))
    episodic = gae(terminated)
    assert intrinsic == pytest.approx(flat, abs=1e-6)
    assert bool(jnp.any(jnp.abs(intrinsic - episodic) > 1e-3))


def test_the_target_never_moves_and_the_predictor_does():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    after = env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    assert not moved(state.random_network_params, after.random_network_params)
    assert moved(state.predictor_params, after.predictor_params)


def test_training_the_predictor_drives_the_error_down():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    transitions = rnd_rollout(2, 3, obs, jnp.zeros((2, 3)))
    state, _ = env.init(key, frame(3, obs[0]))
    before = float(jnp.mean(errors_of(env, state, transitions)))
    step = jax.jit(lambda state, _: (env.update(state, key, transitions), None))
    state, _ = jax.lax.scan(step, state, None, length=200)
    after = float(jnp.mean(errors_of(env, state, transitions)))
    assert after < before


def test_subsampling_the_batch_still_trains_the_predictor():
    env = rnd_build([], proportion=0.25)
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    after = env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    assert moved(state.predictor_params, after.predictor_params)


def test_more_epochs_move_the_predictor_further():
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 6, 4))
    transitions = rnd_rollout(4, 6, obs, jnp.zeros((4, 6)))

    def travelled(epochs):
        env = rnd_build([], epochs=epochs, num_minibatches=2)
        state, _ = env.init(key, frame(6, obs[0]))
        after = env.update(state, key, transitions)
        return sum(
            float(jnp.sum(jnp.abs(a - b)))
            for a, b in zip(
                jax.tree.leaves(state.predictor_params),
                jax.tree.leaves(after.predictor_params),
            )
        )

    assert travelled(8) > travelled(1)


def test_minibatches_must_divide_the_environments():
    env = rnd_build([], num_minibatches=4)
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 6, 4))
    state, _ = env.init(key, frame(6, obs[0]))
    with pytest.raises(AssertionError, match="6 environments"):
        env.update(state, key, rnd_rollout(2, 6, obs, jnp.zeros((2, 6))))


def test_the_normaliser_tracks_the_discounted_return_not_the_raw_error():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (8, 4, 4))
    transitions = rnd_rollout(8, 4, obs, jnp.zeros((8, 4)))
    state, _ = env.init(key, frame(4, obs[0]))
    raw = errors_of(env, state, transitions)
    after = env.update(state, key, transitions)

    _, trailed = env.accumulate(state, raw)
    _, spread = after.reward_normalizer.settled()
    assert float(spread) == pytest.approx(float(jnp.var(trailed)), rel=1e-3)
    assert float(jnp.var(trailed)) > float(jnp.var(raw))


def test_the_accumulator_survives_across_updates():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 3, 4))
    transitions = rnd_rollout(4, 3, obs, jnp.zeros((4, 3)))
    state, _ = env.init(key, frame(3, obs[0]))
    assert float(jnp.max(jnp.abs(state.intrinsic_returns))) == 0.0
    once = env.update(state, key, transitions)
    twice = env.update(once, key, transitions)
    assert float(jnp.min(once.intrinsic_returns)) > 0.0
    assert float(jnp.min(twice.intrinsic_returns)) > float(
        jnp.min(once.intrinsic_returns)
    )


def test_observation_statistics_accumulate():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4)) + 5.0
    state, _ = env.init(key, frame(3, obs[0]))
    assert float(state.obs_normalizer.steps) == 0.0
    after = env.update(state, key, rnd_rollout(2, 3, obs, jnp.zeros((2, 3))))
    assert float(after.obs_normalizer.steps) == 1.0
    centre, _ = after.obs_normalizer.settled()
    assert float(jnp.mean(centre)) > 4.0


def test_state_reads_forward_to_the_wrapped_algorithm():
    env = rnd_build([])
    key = jax.random.key(0)
    obs = jax.random.normal(key, (2, 3, 4))
    state, _ = env.init(key, frame(3, obs[0]))
    assert state.params is state.algorithm_state.params


def exploring(algorithm, environment, num_envs, num_steps):
    explorer = RND(
        algorithm=algorithm,
        random_network=Embed(),
        predictor_network=Embed(),
        critic_network=Scalar(),
        optimizer=optax.adam(1e-3),
        intrinsic_coefficient=0.5,
        update_epochs=2,
        num_minibatches=2,
    )
    return zoo.online(explorer, environment, num_envs, num_steps)


def test_a_real_ppo_trains_under_the_wrapper():
    podracer = zoo.ppo(corridor(), podracer=exploring)
    state = podracer.init(jax.random.key(0))
    before = jax.tree.map(jnp.copy, state.algorithm_state.predictor_params)
    state, _ = podracer.train(state, jax.random.key(1), 3)
    assert moved(before, state.algorithm_state.predictor_params)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(state.algorithm_state.params)
    )
