import importlib.util
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import lox
import numpy as np
import pytest
import zoo
from dummies import Corridor, Dial, Team, reach, recall
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import environments
from boonta.algorithms.wrappers import Versus
from boonta.environments import peanut_gb as gb
from boonta.environments import wrappers
from boonta.environments.dune_sea import ChainOfForks, TMaze, guess_number
from boonta.environments.dune_sea.connectx import (
    ConnectX,
    ConnectXState,
    Negamax,
    Uniform,
)
from boonta.environments.gymnasium import Gymnasium, convert, make
from boonta.environments.spaces import Space
from boonta.environments.wrappers import (
    MCP,
    PBRS,
    UED,
    Batched,
    ChunkAction,
    ClipAction,
    ClipReward,
    DomainRandomization,
    FlattenObservation,
    Group,
    LogInfo,
    MaskObservation,
    NormalizeReward,
    OptimisticAutoReset,
    PadAction,
    PadObservation,
    PoolAutoReset,
    Reasoning,
    RecordEpisodeStatistics,
    SameStepAutoReset,
    Stagger,
    StickyAction,
    TimeAwareObservation,
    TimeLimit,
    TransformAction,
    TransformObservation,
    TransformReward,
    Vectorize,
    Wrapper,
)
from boonta.utils import get_partition_spec

NUM_ENVS = 8


def identity(value):
    return value


class Lever(Dial):
    def action_space(self) -> Space:
        return Space((1,), jnp.float32, -1.0, 1.0)


STACKS = [
    pytest.param(lambda: Vectorize(Dial(), NUM_ENVS), id="vectorize"),
    pytest.param(
        lambda: SameStepAutoReset(Dial(), NUM_ENVS), id="same_step_auto_reset"
    ),
    pytest.param(lambda: UED(SameStepAutoReset(Dial(), NUM_ENVS)), id="ued"),
    pytest.param(
        lambda: OptimisticAutoReset(Dial(), NUM_ENVS, ratio=2),
        id="optimistic_auto_reset",
    ),
    pytest.param(lambda: PoolAutoReset(Dial(), NUM_ENVS, size=4), id="pool_auto_reset"),
    pytest.param(
        lambda: Group(SameStepAutoReset(Dial(), NUM_ENVS), num_steps=4),
        id="group",
    ),
    pytest.param(
        lambda: RecordEpisodeStatistics(Vectorize(Dial(), NUM_ENVS)),
        id="record_episode_statistics",
    ),
    pytest.param(lambda: Vectorize(TimeLimit(Dial(), 100), NUM_ENVS), id="time_limit"),
    pytest.param(
        lambda: Stagger(SameStepAutoReset(Dial(), NUM_ENVS), spread=4), id="stagger"
    ),
    pytest.param(lambda: Vectorize(StickyAction(Dial()), NUM_ENVS), id="sticky_action"),
    pytest.param(
        lambda: Vectorize(ChunkAction(Dial(), 3), NUM_ENVS), id="chunk_action"
    ),
    pytest.param(
        lambda: Vectorize(TimeAwareObservation(Dial(), 100), NUM_ENVS),
        id="time_aware_observation",
    ),
    pytest.param(
        lambda: Vectorize(PBRS(Dial(), jnp.sum, gamma=0.9), NUM_ENVS), id="pbrs"
    ),
    pytest.param(
        lambda: Vectorize(Reasoning(Dial(), num_tokens=2), NUM_ENVS), id="reasoning"
    ),
    pytest.param(
        lambda: NormalizeReward(Vectorize(Dial(), NUM_ENVS)), id="normalize_reward"
    ),
    pytest.param(lambda: Vectorize(ClipAction(Dial()), NUM_ENVS), id="clip_action"),
    pytest.param(lambda: Vectorize(ClipReward(Dial()), NUM_ENVS), id="clip_reward"),
    pytest.param(
        lambda: Vectorize(FlattenObservation(Dial()), NUM_ENVS),
        id="flatten_observation",
    ),
    pytest.param(lambda: LogInfo(Vectorize(Dial(), NUM_ENVS)), id="log_info"),
    pytest.param(
        lambda: Vectorize(MaskObservation(Dial(), jnp.ones(3)), NUM_ENVS),
        id="mask_observation",
    ),
    pytest.param(
        lambda: Vectorize(TransformAction(Dial(), identity), NUM_ENVS),
        id="transform_action",
    ),
    pytest.param(
        lambda: Vectorize(TransformObservation(Dial(), identity), NUM_ENVS),
        id="transform_observation",
    ),
    pytest.param(
        lambda: Vectorize(TransformReward(Dial(), identity), NUM_ENVS),
        id="transform_reward",
    ),
    pytest.param(lambda: Batched(Vectorize(Dial(), NUM_ENVS), NUM_ENVS), id="batched"),
    pytest.param(
        lambda: Vectorize(
            DomainRandomization(Dial(), lambda key, params: params + 1.0), NUM_ENVS
        ),
        id="domain_randomization",
    ),
    pytest.param(lambda: Vectorize(tool(Dial()), NUM_ENVS), id="mcp"),
    pytest.param(lambda: Vectorize(PadAction(Lever(), 3), NUM_ENVS), id="pad_action"),
    pytest.param(
        lambda: Vectorize(
            PadObservation(
                TransformObservation(Dial(), lambda obs: {"dial": obs}), "dial", 5
            ),
            NUM_ENVS,
        ),
        id="pad_observation",
    ),
    pytest.param(
        lambda: RecordEpisodeStatistics(Vectorize(Team(Dial(), 2), NUM_ENVS)),
        id="record_multi_agent_episode_statistics",
    ),
    pytest.param(
        lambda: RecordEpisodeStatistics(
            LogInfo(Vectorize(TimeLimit(Dial(), 100), NUM_ENVS))
        ),
        id="a_mixed_stack",
    ),
    pytest.param(
        lambda: Vectorize(tool(Dial(), prompt=np.arange(2)), NUM_ENVS), id="prompt"
    ),
]


def idle(environment):
    space = environment.action_space()
    return jnp.zeros((NUM_ENVS, *space.shape), space.dtype)


def test_the_stacks_cover_every_wrapper():
    covered = set()
    for param in STACKS:
        (build,) = param.values
        environment = build()
        while isinstance(environment, Wrapper):
            covered.add(type(environment))
            environment = environment._env
    exported = {getattr(wrappers, name) for name in wrappers.__all__}
    expected = {
        kind
        for kind in exported
        if isinstance(kind, type) and issubclass(kind, Wrapper)
    }
    assert expected - covered == {Wrapper}


@pytest.mark.parametrize("build", STACKS)
def test_every_wrapper_forwards_updates_masks_and_observations(build):
    environment = build()
    state, timestep = environment.init(jax.random.key(0))
    if not environment.wraps(MCP):
        observed = jax.tree.leaves(environment.observe(state))
        emitted = jax.tree.leaves(timestep.obs)
        assert len(observed) == len(emitted)
        for seen, shown in zip(observed, emitted):
            np.testing.assert_array_equal(seen, shown)

    state = environment.update(state, jax.random.key(2), setting=7.0)
    mask = environment.action_mask(state)
    if jnp.issubdtype(environment.action_space().dtype, jnp.integer):
        assert mask.shape[:-1] == idle(environment).shape
    mask = mask[..., :2]
    shown = [True, True] if environment.wraps(MCP) else [True, False]
    np.testing.assert_array_equal(mask, np.broadcast_to(shown, mask.shape))

    _, stepped = environment.step(jax.random.key(1), state, idle(environment))
    np.testing.assert_array_equal(stepped.info["clock"] > 0, True)
    unwrapped = jax.tree.leaves(state, is_leaf=lambda leaf: hasattr(leaf, "setting"))
    settings = [leaf.setting for leaf in unwrapped if hasattr(leaf, "setting")]
    assert settings
    for setting in settings:
        np.testing.assert_array_equal(setting, 7.0)


def missing(package):
    return importlib.util.find_spec(package) is None


ADAPTERS = [
    pytest.param("gymnax", "Breakout-MinAtar", {}, id="minatar"),
    pytest.param("gymnax", "CartPole-v1", {}, id="classic_control"),
    pytest.param(
        "dune_sea", "connectx", {"rows": 6, "columns": 7, "inarow": 4}, id="connectx"
    ),
    pytest.param(
        "bluffjax",
        "kuhn_poker",
        {},
        id="bluffjax_kuhn_poker",
        marks=pytest.mark.skipif(missing("bluffjax"), reason="needs bluffjax"),
    ),
    pytest.param(
        "bluffjax",
        "goofspiel",
        {},
        id="bluffjax_goofspiel",
        marks=pytest.mark.skipif(missing("bluffjax"), reason="needs bluffjax"),
    ),
    pytest.param(
        "bluffjax",
        "werewolf",
        {},
        id="bluffjax_werewolf",
        marks=pytest.mark.skipif(missing("bluffjax"), reason="needs bluffjax"),
    ),
    pytest.param("dune_sea", "chain_of_forks", {"depth": 6}, id="chain_of_forks"),
    pytest.param("dune_sea", "t_maze", {"length": 4}, id="t_maze"),
    pytest.param(
        "jaxued",
        "Maze",
        {},
        id="jaxued_maze",
        marks=pytest.mark.skipif(missing("jaxued"), reason="needs jaxued"),
    ),
    pytest.param(
        "jaxued",
        "CartPole",
        {},
        id="jaxued_cartpole",
        marks=pytest.mark.skipif(missing("jaxued"), reason="needs jaxued"),
    ),
    pytest.param(
        "kinetix",
        None,
        {"action_type": "multi_discrete", "observation_type": "symbolic_entity"},
        id="kinetix",
        marks=pytest.mark.skipif(missing("kinetix"), reason="needs kinetix"),
    ),
]


@pytest.mark.parametrize("namespace, env_id, kwargs", ADAPTERS)
def test_a_step_returns_exactly_the_types_init_returns(namespace, env_id, kwargs):
    from boonta import environments

    environment = environments.make(namespace, env_id, kwargs=kwargs)
    first = environment.init(jax.random.key(0))
    state, _ = first
    space = environment.action_space()
    action = jnp.zeros(space.shape, space.dtype)
    second = jax.jit(environment.step)(jax.random.key(1), state, action)
    assert jax.tree.structure(second) == jax.tree.structure(first)
    for after, before in zip(jax.tree.leaves(second), jax.tree.leaves(first)):
        assert jax.typeof(after) == jax.typeof(before)


def test_log_flags_passes_reconfiguration_and_the_action_mask_through():
    from boonta.environments.peanut_gb import pokemon_red

    environment = pokemon_red.LogFlags(Dial())
    state, _ = environment.init(jax.random.key(0))
    state = environment.update(state, jax.random.key(2), setting=7.0)
    assert float(state.setting) == 7.0
    np.testing.assert_array_equal(environment.action_mask(state), [True, False])


def play(environment, state, actions, step=None):
    step = step or environment.step
    timesteps = []
    for index, action in enumerate(actions):
        state, timestep = step(jax.random.key(index + 1), state, action)
        timesteps.append(timestep)
    return state, timesteps


def cue(state):
    return state.cue


def test_same_step_auto_reset_reports_the_end_and_shows_the_next_start():
    environment = SameStepAutoReset(recall(), 1)
    state, _ = environment.init(jax.random.key(0))
    answer = state.cue
    state, (_, _, last) = play(environment, state, [answer] * 3)

    assert bool(last.terminated[0]) and float(last.reward[0]) == 1.0
    assert int(state.clock[0]) == 0
    np.testing.assert_array_equal(last.obs, environment.observe(state))


def test_optimistic_auto_reset_restarts_every_finished_environment():
    environment = OptimisticAutoReset(recall(), NUM_ENVS, ratio=2)
    state, _ = environment.init(jax.random.key(0))
    state, timesteps = play(environment, state, [jnp.zeros(NUM_ENVS, jnp.int32)] * 3)
    assert bool(timesteps[-1].terminated.all())
    np.testing.assert_array_equal(state.clock, 0)


def test_pool_auto_reset_starts_and_restarts_every_environment_from_its_pool():
    environment = PoolAutoReset(recall(), NUM_ENVS, size=2)
    pool = set(np.asarray(environment.initial.obs).reshape(2, -1).sum(axis=-1).tolist())
    state, timestep = environment.init(jax.random.key(0))
    assert (
        set(np.asarray(timestep.obs).reshape(NUM_ENVS, -1).sum(axis=-1).tolist())
        <= pool
    )
    state, timesteps = play(environment, state, [jnp.zeros(NUM_ENVS, jnp.int32)] * 3)
    assert bool(timesteps[-1].terminated.all())
    np.testing.assert_array_equal(state.clock, 0)
    assert (
        set(np.asarray(timesteps[-1].obs).reshape(NUM_ENVS, -1).sum(axis=-1).tolist())
        <= pool
    )


def test_a_group_restarts_each_group_from_one_start():
    environment = Group(SameStepAutoReset(Dial(), NUM_ENVS), num_steps=4, group_size=2)
    state, _ = environment.init(jax.random.key(0))
    state, timesteps = play(environment, state, [jnp.zeros(NUM_ENVS, jnp.int32)] * 4)
    noise = np.asarray(state.env_state.noise).reshape(-1, 2)

    assert bool(timesteps[-1].truncated.all()) and not bool(
        timesteps[-1].terminated.any()
    )
    np.testing.assert_array_equal(state.env_state.clock, 0)
    np.testing.assert_array_equal(noise[:, 0], noise[:, 1])
    assert len(np.unique(noise[:, 0])) > 1


def test_a_batched_environment_restarts_its_groups_from_one_start():
    environment = Group(
        Stagger(Batched(Vectorize(Dial(), NUM_ENVS), NUM_ENVS), spread=100),
        num_steps=4,
        group_size=2,
    )
    state, _ = environment.init(jax.random.key(0))
    noise = np.asarray(state.env_state.env_state.noise).reshape(-1, 2)
    np.testing.assert_array_equal(noise[:, 0], noise[:, 1])
    assert len(np.unique(noise[:, 0])) > 1


def test_stagger_cuts_each_environment_of_a_batch_once():
    environment = Stagger(Batched(Vectorize(Dial(), NUM_ENVS), NUM_ENVS), spread=4)
    state, _ = environment.init(jax.random.key(0))
    budget = np.asarray(state.budget)
    state, timesteps = play(environment, state, [jnp.zeros(NUM_ENVS, jnp.int32)] * 6)
    cuts = np.stack([np.asarray(timestep.truncated) for timestep in timesteps])
    np.testing.assert_array_equal(cuts.sum(axis=0), 1)
    np.testing.assert_array_equal(cuts.argmax(axis=0), budget)
    for index, timestep in enumerate(timesteps):
        clocks = np.asarray(timestep.obs[:, 0])
        np.testing.assert_array_equal(clocks[cuts[index]], 0)


def statistics(environment, actions):
    def run(key):
        state, _ = environment.init(key)

        def step(state, inputs):
            key, action = inputs
            state, timestep = environment.step(key, state, action)
            return state, timestep.reward

        keys = jax.random.split(key, len(actions))
        return jax.lax.scan(step, state, (keys, jnp.stack(actions)))

    (_, rewards), logs = lox.spool(run)(jax.random.key(0))
    finished = {
        name: np.asarray(values).ravel()[~np.isnan(np.asarray(values).ravel())]
        for name, values in logs.items()
    }
    return np.asarray(rewards), finished


def test_episode_statistics_log_each_finished_episode_once():
    gamma = 0.5
    environment = RecordEpisodeStatistics(
        SameStepAutoReset(Corridor(), NUM_ENVS), gamma=gamma
    )
    forward = [jnp.full(NUM_ENVS, step % 3 % 2, jnp.int32) for step in range(9)]
    rewards, logs = statistics(environment, forward)

    np.testing.assert_array_equal(logs["episode_statistics/episode_return"], 1.0)
    np.testing.assert_array_equal(logs["episode_statistics/episode_length"], 3)
    np.testing.assert_allclose(
        logs["episode_statistics/discounted_episode_return"], gamma**2
    )
    assert len(logs["episode_statistics/episode_return"]) == 3 * NUM_ENVS
    assert logs["episode_statistics/episode_return"].sum() == rewards.sum()


def test_every_grouped_window_cut_is_logged_as_an_episode():
    environment = RecordEpisodeStatistics(
        Group(SameStepAutoReset(Corridor(), NUM_ENVS), num_steps=4)
    )
    rewards, logs = statistics(environment, [jnp.ones(NUM_ENVS, jnp.int32)] * 16)
    assert len(logs["episode_statistics/episode_return"]) == 4 * NUM_ENVS
    assert logs["episode_statistics/episode_return"].sum() == rewards.sum()


def test_a_time_limit_truncates_once_and_never_overrides_a_termination():
    environment = TimeLimit(Dial(), 3)
    state, _ = environment.init(jax.random.key(0))
    _, timesteps = play(environment, state, [jnp.int32(0)] * 3)
    np.testing.assert_array_equal(
        [bool(t.truncated) for t in timesteps], [False, False, True]
    )

    environment = TimeLimit(recall(), 3)
    state, _ = environment.init(jax.random.key(0))
    _, timesteps = play(environment, state, [jnp.int32(0)] * 3)
    assert bool(timesteps[-1].terminated) and not bool(timesteps[-1].truncated)


def test_stagger_cuts_each_environment_once_inside_its_spread():
    spread = 6
    environment = Stagger(SameStepAutoReset(Dial(), 64), spread=spread)
    state, _ = environment.init(jax.random.key(0))
    budgets = np.asarray(state.budget)
    assert budgets.min() >= 0 and budgets.max() < spread and len(np.unique(budgets)) > 1

    state, timesteps = play(
        environment,
        state,
        [jnp.zeros(64, jnp.int32)] * 3 * spread,
        jax.jit(environment.step),
    )
    cuts = np.stack([np.asarray(t.truncated) for t in timesteps]).sum(0)
    np.testing.assert_array_equal(cuts, 1)
    assert len(np.unique(np.asarray(state.env_state.clock))) > 1


def test_stagger_never_marks_a_natural_end_or_logs_its_own_cut():
    environment = Stagger(
        RecordEpisodeStatistics(SameStepAutoReset(recall(), 64)), spread=6
    )
    _, logs = statistics(environment, [jnp.zeros(64, jnp.int32)] * 12)
    np.testing.assert_array_equal(logs["episode_statistics/episode_length"], 3)


def test_normalized_rewards_divide_by_the_spread_of_returns():
    environment = NormalizeReward(SameStepAutoReset(reach(), 256), gamma=0.0)
    state, _ = environment.init(jax.random.key(0))
    state, timesteps = play(environment, state, [jnp.zeros((256, 2))] * 30)
    rewards = np.asarray(timesteps[-1].reward)
    assert abs(rewards.std() - 1.0) < 0.2


def test_each_agent_normalizes_its_rewards_by_its_own_spread():
    scales = jnp.array([1.0, 10.0])
    team = TransformReward(Team(Dial(), 2), lambda reward: reward + scales)
    environment = NormalizeReward(Vectorize(team, NUM_ENVS))
    state, _ = environment.init(jax.random.key(0))
    state, timesteps = play(
        environment, state, [jnp.zeros((NUM_ENVS, 2), jnp.int32)] * 5
    )
    rewards = np.asarray(timesteps[-1].reward)
    assert rewards.shape == (NUM_ENVS, 2)
    np.testing.assert_allclose(rewards[:, 0], rewards[:, 1], rtol=1e-4)


def test_clip_action_clips_what_runs_and_reports_what_was_asked():
    environment = ClipAction(reach())
    state, _ = environment.init(jax.random.key(0))
    _, timestep = environment.step(jax.random.key(1), state, jnp.full(2, 5.0))
    np.testing.assert_allclose(
        timestep.reward, 1.0 - jnp.mean(jnp.abs(1.0 - state.cue))
    )


def test_a_certain_sticky_action_repeats_the_first_one():
    environment = StickyAction(Corridor(), probability=1.0)
    state, _ = environment.init(jax.random.key(0))
    state, _ = play(environment, state, [jnp.int32(0), jnp.int32(1), jnp.int32(0)])
    assert int(state.action) == 0
    assert int(state.env_state.position) == 1


def test_a_chunk_of_actions_plays_in_order_and_stops_at_the_episode_end():
    environment = ChunkAction(Corridor(length=4), size=3)
    assert environment.action_space().shape == (3,)
    state, _ = environment.init(jax.random.key(0))
    state, timestep = environment.step(jax.random.key(1), state, jnp.array([0, 1, 1]))
    assert int(state.position) == 1
    assert int(state.clock) == 3
    assert float(timestep.reward) == 0.0
    assert not bool(timestep.terminated)
    state, timestep = environment.step(jax.random.key(2), state, jnp.array([1, 0, 1]))
    assert int(state.position) == 3
    assert int(state.clock) == 5
    assert float(timestep.reward) == 1.0
    assert bool(timestep.terminated)


def test_time_aware_observations_count_up_and_restart_with_the_episode():
    environment = SameStepAutoReset(TimeAwareObservation(recall(), time_limit=4), 1)
    state, _ = environment.init(jax.random.key(0))
    _, timesteps = play(environment, state, [jnp.zeros(1, jnp.int32)] * 4)
    np.testing.assert_allclose(
        [float(t.obs[0, -1]) for t in timesteps], [-0.25, 0.0, -0.5, -0.25]
    )


def test_pbrs_adds_the_discounted_change_in_potential():
    gamma = 0.9
    environment = PBRS(Dial(), lambda obs: obs[0], gamma=gamma)
    state, _ = environment.init(jax.random.key(0))
    _, timesteps = play(environment, state, [jnp.int32(0)] * 3)
    np.testing.assert_allclose(
        [float(t.reward) for t in timesteps],
        [gamma * 1 - 0, gamma * 2 - 1, gamma * 3 - 2],
        rtol=1e-6,
    )


def test_a_reasoning_token_freezes_the_game_and_costs_its_price():
    environment = Reasoning(Dial(), num_tokens=2, cost=0.5)
    state, _ = environment.init(jax.random.key(0))
    state, (thought, action) = play(environment, state, [jnp.int32(2), jnp.int32(0)])
    assert float(thought.reward) == -0.5 and float(thought.info["clock"]) == 0.0
    assert float(action.info["clock"]) == 1.0
    assert environment.action_space().num_actions == 4


def tool(environment, start=0, end=0, prompt=()):
    return MCP(
        environment,
        to_action=lambda arguments, cursor: jnp.int32(0),
        to_tokens=lambda obs: obs.astype(jnp.int32),
        start=start,
        end=end,
        pad=0,
        vocab_size=4,
        capacity=4,
        observation_shape=(3,),
        prompt=prompt,
    )


def test_a_tool_call_reports_the_truncation_of_the_step_it_fires():
    environment = tool(TimeLimit(Dial(), 2), start=1, end=2)
    state, _ = environment.init(jax.random.key(0))
    _, timesteps = play(
        environment, state, [jnp.int32(token) for token in (1, 2, 1, 2)]
    )
    np.testing.assert_array_equal(
        [bool(t.truncated) for t in timesteps], [False, False, False, True]
    )


def test_every_wrapper_reports_the_time_limit_of_the_game_it_wraps():
    from boonta.environments import gymnax

    cartpole = gymnax.make("CartPole-v1", params={"max_steps_in_episode": 7})
    assert RecordEpisodeStatistics(SameStepAutoReset(cartpole, 2)).time_limit() == 7
    assert Vectorize(TimeLimit(cartpole, 5), 2).time_limit() == 5

    with pytest.raises(NotImplementedError):
        Vectorize(Dial(), 2).time_limit()


RENDERED = [
    "Breakout-MinAtar",
    "Catch-bsuite",
    "Pong-misc",
]


@pytest.mark.parametrize("env_id", RENDERED)
def test_gymnax_draws_one_environment_through_its_wrappers_with_its_own_renderer(
    env_id,
):
    import matplotlib.pyplot as plt

    from boonta.environments import gymnax

    environment = RecordEpisodeStatistics(SameStepAutoReset(gymnax.make(env_id), 2))
    state, _ = environment.init(jax.random.key(0))
    frame = environment.render(jax.tree.map(lambda leaf: leaf[0], state))
    action = jnp.zeros(
        (2, *environment.action_space().shape), environment.action_space().dtype
    )
    next_state, _ = environment.step(jax.random.key(1), state, action)
    next_frame = environment.render(jax.tree.map(lambda leaf: leaf[0], next_state))

    assert frame.dtype == np.uint8 and next_frame.dtype == np.uint8
    _, _, channels = frame.shape
    assert channels == 3
    assert next_frame.shape == frame.shape
    assert len(np.unique(frame.reshape(-1, 3), axis=0)) > 1
    assert plt.get_fignums() == []


def test_a_gymnax_game_gymnax_cannot_draw_refuses_to_render():
    from boonta.environments import gymnax

    environment = gymnax.make("DeepSea-bsuite")
    state, _ = environment.init(jax.random.key(0))
    with pytest.raises(NotImplementedError):
        environment.render(state)


def test_the_prompt_opens_every_episode_and_pads_every_other_observation():
    environment = tool(Dial(), start=1, end=2, prompt=np.arange(7, 10))
    state, timestep = environment.init(jax.random.key(0))
    assert environment.observation_space()["tokens"].shape == (7,)
    assert environment.observation_space()["valid"].shape == (7,)
    np.testing.assert_array_equal(timestep.obs["tokens"][:4], [0, 7, 8, 9])
    np.testing.assert_array_equal(timestep.obs["valid"][:4], [False, True, True, True])
    _, timesteps = play(environment, state, [jnp.int32(token) for token in (1, 2, 0)])
    np.testing.assert_array_equal(timesteps[1].obs["tokens"][:4], [2, 0, 0, 0])
    np.testing.assert_array_equal(
        timesteps[1].obs["valid"][:4], [True, False, False, False]
    )
    np.testing.assert_array_equal(timesteps[2].obs["tokens"][:4], [0, 0, 0, 0])
    np.testing.assert_array_equal(
        timesteps[2].obs["valid"][:4], [True, False, False, False]
    )


def test_tool_calls_stretch_the_time_limit():
    assert tool(TimeLimit(Dial(), 4)).time_limit() == 4 * 32


def test_flatten_observation_flattens_the_space_too():
    environment = FlattenObservation(
        TransformObservation(Dial(), lambda obs: obs.reshape(3, 1))
    )
    _, timestep = environment.init(jax.random.key(0))
    assert timestep.obs.shape == (3,)
    assert environment.observation_space().shape == (3,)


def test_record_episode_statistics_handles_single_and_multi_agent_envs():
    multi = RecordEpisodeStatistics(Vectorize(Team(Dial(), 2), 4))
    multi_state, _ = multi.init(jax.random.key(0))
    assert multi_state.episode_returns.shape == (4, 2)
    assert multi_state.episode_lengths.shape == (4,)

    single = RecordEpisodeStatistics(Vectorize(Dial(), 4))
    single_state, _ = single.init(jax.random.key(0))
    assert single_state.episode_returns.shape == (4,)
    assert single_state.episode_lengths.shape == (4,)
    single_state, _ = single.step(jax.random.key(1), single_state, jnp.zeros((4,)))
    assert single_state.episode_lengths.shape == (4,)


class Flicker(Dial):
    def step(self, key, state, action):
        state, timestep = super().step(key, state, action)
        return state, timestep.replace(terminated=jnp.bool_(True))


THETA = jnp.array([10.0, 20.0, 30.0])
ASSIGNMENT = jnp.arange(NUM_ENVS) % 3
EVERY = jnp.ones(NUM_ENVS, bool)


def ued(game):
    environment = UED(SameStepAutoReset(game, NUM_ENVS))
    state, timestep = environment.init(jax.random.key(0))
    return environment, state, timestep


def assign(environment, state, assignment, restart_mask=False):
    return environment.update(
        state,
        jax.random.key(2),
        theta=THETA,
        weights=jax.nn.one_hot(assignment, 3),
        restart_mask=restart_mask,
    )


def games(state):
    return state.env_state.params


def test_without_a_pool_the_games_own_resets_run():
    environment, state, timestep = ued(Flicker())
    np.testing.assert_array_equal(timestep.info["theta"], -1)
    state, (_, second) = play(environment, state, [idle(environment)] * 2)
    np.testing.assert_array_equal(second.info["theta"], -1)
    np.testing.assert_array_equal(games(state), 0.0)


def test_the_first_step_with_a_pool_cuts_every_episode_and_starts_its_draw():
    environment, state, _ = ued(Dial())
    state, _ = play(environment, state, [idle(environment)] * 2)
    state = assign(environment, state, ASSIGNMENT)
    state, (cut, after) = play(environment, state, [idle(environment)] * 2)
    np.testing.assert_array_equal(cut.truncated, True)
    np.testing.assert_array_equal(cut.info["theta"], -1)
    np.testing.assert_array_equal(cut.obs[:, 0], 0.0)
    np.testing.assert_array_equal(after.truncated, False)
    np.testing.assert_array_equal(after.info["theta"], ASSIGNMENT)
    np.testing.assert_array_equal(games(state), np.asarray(THETA)[ASSIGNMENT])


def test_an_episode_that_ends_draws_again_from_its_row():
    environment, state, _ = ued(Flicker())
    state = assign(environment, state, ASSIGNMENT)
    state, timesteps = play(environment, state, [idle(environment)] * 4)
    for timestep in timesteps[1:]:
        np.testing.assert_array_equal(timestep.info["theta"], ASSIGNMENT)
        np.testing.assert_array_equal(timestep.obs[:, 0], 0.0)
    state = assign(environment, state, jnp.ones(NUM_ENVS, jnp.int32))
    state, (finished, next_step) = play(environment, state, [idle(environment)] * 2)
    np.testing.assert_array_equal(finished.info["theta"], ASSIGNMENT)
    np.testing.assert_array_equal(next_step.info["theta"], 1)
    np.testing.assert_array_equal(games(state), np.asarray(THETA)[1])


def test_only_the_environments_that_finished_or_were_cut_start_again():
    environment, state, _ = ued(Dial())
    state = assign(environment, state, ASSIGNMENT)
    state, _ = play(environment, state, [idle(environment)] * 2)
    restart_mask = jnp.arange(NUM_ENVS) % 2 == 0
    state = assign(environment, state, jnp.zeros(NUM_ENVS, jnp.int32), restart_mask)
    state, (cut, after) = play(environment, state, [idle(environment)] * 2)
    np.testing.assert_array_equal(cut.truncated, restart_mask)
    np.testing.assert_array_equal(
        after.info["theta"], jnp.where(restart_mask, 0, ASSIGNMENT)
    )
    np.testing.assert_array_equal(after.obs[:, 0], jnp.where(restart_mask, 1.0, 3.0))


def test_a_shared_row_draws_each_theta_from_the_weights():
    environment, state, _ = ued(Dial())
    state = environment.update(
        state, jax.random.key(2), theta=THETA, weights=jnp.array([1.0, 0.0, 3.0])
    )
    state, (_, after) = play(environment, state, [idle(environment)] * 2)
    drawn = np.asarray(after.info["theta"])
    assert set(np.unique(drawn)) <= {0, 2}
    np.testing.assert_array_equal(games(state), np.asarray(THETA)[drawn])


def test_a_restart_without_a_pool_leaves_every_game_alone():
    environment, state, _ = ued(Dial())
    state = environment.update(state, jax.random.key(2), restart_mask=EVERY)
    state, (cut, after) = play(environment, state, [idle(environment)] * 2)
    np.testing.assert_array_equal(cut.truncated, False)
    np.testing.assert_array_equal(after.info["theta"], -1)
    np.testing.assert_array_equal(after.obs[:, 0], 2.0)


def test_the_pool_stays_replicated_inside_a_sharded_state():
    environment, state, _ = ued(Dial())
    state = assign(environment, state, ASSIGNMENT)
    specs = get_partition_spec(state, P("data"))
    assert jax.tree.leaves(specs.theta) == [P()]
    assert specs.weights == P("data")
    assert specs.restart_mask == P("data")
    assert specs.level_indices == P("data")


JAXUED = pytest.mark.skipif(
    importlib.util.find_spec("jaxued") is None, reason="needs jaxued"
)

CORRIDOR = """
.....
#####
.>.G.
#####
.....
"""


def maze(**kwargs):
    from boonta import environments

    return environments.make("jaxued", "Maze", kwargs=kwargs)


def corridor():
    from jaxued.environments.maze import Level

    return Level.from_str(CORRIDOR).pad_to_shape(13, 13)


def same_leaves(left, right):
    left, right = jax.tree.leaves(left), jax.tree.leaves(right)
    assert len(left) == len(right)
    for seen, shown in zip(left, right):
        np.testing.assert_array_equal(seen, shown)


def control(env_id):
    from boonta import environments

    return lambda: environments.make("jaxued", env_id)


GAMES = [
    pytest.param(maze, id="maze"),
    pytest.param(control("CartPole"), id="cartpole"),
    pytest.param(control("Acrobot"), id="acrobot"),
    pytest.param(control("Pendulum"), id="pendulum"),
]

CONTROLS = GAMES[1:]


def recipe_stack(game):
    return lambda: RecordEpisodeStatistics(UED(SameStepAutoReset(game(), NUM_ENVS)))


@JAXUED
def test_the_maze_draws_one_environment_through_the_recipe_stack():
    environment = recipe_stack(maze)()
    state, _ = environment.init(jax.random.key(0))
    frame = np.asarray(environment.render(jax.tree.map(lambda leaf: leaf[0], state)))
    next_state, _ = environment.step(jax.random.key(1), state, idle(environment))
    next_frame = np.asarray(
        environment.render(jax.tree.map(lambda leaf: leaf[0], next_state))
    )

    assert frame.dtype == np.uint8 and next_frame.dtype == np.uint8
    _, _, channels = frame.shape
    assert channels == 3
    assert next_frame.shape == frame.shape
    assert len(np.unique(frame.reshape(-1, 3), axis=0)) > 1


@JAXUED
def test_a_jaxued_game_without_a_renderer_refuses_to_render():
    environment = recipe_stack(control("CartPole"))()
    state, _ = environment.init(jax.random.key(0))
    with pytest.raises(NotImplementedError):
        environment.render(jax.tree.map(lambda leaf: leaf[0], state))


JAXUED_STACKS = [
    *GAMES,
    *[
        pytest.param(recipe_stack(*param.values), id=f"{param.id}_recipe_stack")
        for param in GAMES
    ],
]


@JAXUED
@pytest.mark.parametrize("build", JAXUED_STACKS)
def test_jaxued_games_observe_what_they_emit_through_every_wrapper(build):
    environment = build()
    state, timestep = environment.init(jax.random.key(0))
    same_leaves(environment.observe(state), timestep.obs)
    space = environment.action_space()
    action = jnp.zeros((*timestep.reward.shape, *space.shape), space.dtype)
    state, timestep = environment.step(jax.random.key(1), state, action)
    same_leaves(environment.observe(state), timestep.obs)


@JAXUED
@pytest.mark.parametrize("build", JAXUED_STACKS)
def test_reconfiguration_reaches_jaxued_games_through_every_wrapper(build):
    environment = build()
    state, _ = environment.init(jax.random.key(0))
    updated = environment.update(state, jax.random.key(1), setting=7.0)
    same_leaves(updated, state)


@JAXUED
@pytest.mark.parametrize("build", GAMES)
def test_jaxued_games_step_into_the_state_they_were_given(build):
    environment = build()
    state, _ = environment.init(jax.random.key(0))
    space = environment.action_space()
    action = jnp.zeros(space.shape, space.dtype)
    stepped, _ = environment.step(jax.random.key(1), state, action)
    assert jax.tree.structure(stepped) == jax.tree.structure(state)
    for after, before in zip(jax.tree.leaves(stepped), jax.tree.leaves(state)):
        assert after.dtype == before.dtype and after.shape == before.shape


@JAXUED
def test_an_update_with_a_level_restarts_the_maze_at_that_level():
    environment = maze()
    state, _ = environment.init(jax.random.key(0))
    state, _ = environment.step(jax.random.key(1), state, jnp.int32(2))
    level = corridor()
    assert environment.update(state, jax.random.key(2), setting=7.0) is state

    started = environment.update(state, jax.random.key(3), theta=level)
    np.testing.assert_array_equal(started.wall_map, level.wall_map)
    np.testing.assert_array_equal(started.agent_pos, level.agent_pos)
    np.testing.assert_array_equal(started.agent_dir, level.agent_dir)
    np.testing.assert_array_equal(started.goal_pos, level.goal_pos)
    assert int(started.time) == 0 and not bool(started.terminal)
    obs, _ = environment._env.reset_to_level(
        jax.random.key(2), level, environment._params
    )
    same_leaves(
        environment.observe(started), {"image": obs.image, "agent_dir": obs.agent_dir}
    )


@JAXUED
def test_a_level_reaches_the_maze_through_the_recipe_stack():
    from boonta.environments.jaxued import maze_generator

    environment = UED(SameStepAutoReset(maze(), NUM_ENVS))
    state, _ = environment.init(jax.random.key(0))
    levels = jax.vmap(maze_generator())(jax.random.split(jax.random.key(1), 3))
    state = environment.update(
        state, jax.random.key(2), theta=levels, weights=jnp.zeros(3)
    )
    assignment = jnp.arange(NUM_ENVS) % 3
    state = environment.update(state, jax.random.key(2), assign=assignment)
    turn = jnp.zeros(NUM_ENVS, jnp.int32)
    state, (cut, after) = play(environment, state, [turn, turn])
    np.testing.assert_array_equal(cut.truncated, True)
    np.testing.assert_array_equal(after.info["theta"], assignment)
    games = state.env_state
    np.testing.assert_array_equal(
        games.wall_map, np.asarray(levels.wall_map)[assignment]
    )
    np.testing.assert_array_equal(
        games.goal_pos, np.asarray(levels.goal_pos)[assignment]
    )
    np.testing.assert_array_equal(games.time, 1)


@JAXUED
def test_the_maze_terminates_at_the_goal_and_truncates_at_its_time_limit():
    environment = maze(max_steps_in_episode=3)
    level = corridor()
    state = environment.update(
        environment.init(jax.random.key(0))[0], jax.random.key(1), theta=level
    )

    _, (first, second) = play(environment, state, [jnp.int32(2), jnp.int32(2)])
    assert not bool(first.done)
    assert bool(second.terminated) and not bool(second.truncated)
    assert float(second.reward) > 0

    _, timesteps = play(environment, state, [jnp.int32(0)] * 3)
    assert [bool(timestep.done) for timestep in timesteps] == [False, False, True]
    assert bool(timesteps[-1].truncated) and not bool(timesteps[-1].terminated)

    environment = maze(max_steps_in_episode=2)
    _, (_, last) = play(environment, state, [jnp.int32(2), jnp.int32(2)])
    assert bool(last.terminated) and not bool(last.truncated)


@JAXUED
def test_the_maze_generator_makes_levels_the_maze_plays():
    from boonta.environments.jaxued import maze_generator

    level = maze_generator()(jax.random.key(0))
    assert bool(level.is_well_formatted())
    environment = maze()
    state = environment.update(
        environment.init(jax.random.key(2))[0], jax.random.key(3), theta=level
    )
    np.testing.assert_array_equal(state.wall_map, level.wall_map)


@JAXUED
@pytest.mark.parametrize("build", CONTROLS)
def test_a_control_level_starts_from_a_state_its_key_draws(build):
    environment = build()
    state, _ = environment.init(jax.random.key(0))
    level = environment._sample(jax.random.key(1))
    first = environment.update(state, jax.random.key(2), theta=level)
    again = environment.update(state, jax.random.key(2), theta=level)
    other = environment.update(state, jax.random.key(3), theta=level)
    same_leaves(first, again)
    same_leaves(first.level_params, jax.tree.map(lambda leaf: np.float32(leaf), level))
    assert int(first.time) == 0
    assert not np.array_equal(environment.observe(first), environment.observe(other))


@JAXUED
def test_a_maze_with_named_levels_plays_only_those_levels():
    from jaxued.environments.maze.level import Level, prefabs

    names = ["SixteenRooms", "Labyrinth"]
    named = [Level.from_str(prefabs[name]).pad_to_shape(13, 13) for name in names]
    environment = maze(levels=names)
    seen = set()
    for seed in range(16):
        state, _ = environment.init(jax.random.key(seed))
        matches = [
            index
            for index, level in enumerate(named)
            if np.array_equal(state.wall_map, level.wall_map)
            and np.array_equal(state.goal_pos, level.goal_pos)
        ]
        assert len(matches) == 1
        seen.add(matches[0])
    assert seen == {0, 1}


@JAXUED
def test_the_maze_starts_a_level_the_same_way_whatever_the_key():
    environment = maze()
    state, _ = environment.init(jax.random.key(0))
    same_leaves(
        environment.update(state, jax.random.key(1), theta=corridor()),
        environment.update(state, jax.random.key(2), theta=corridor()),
    )


@JAXUED
@pytest.mark.parametrize("build", CONTROLS)
def test_a_control_level_reaches_the_game_through_the_recipe_stack(build):
    game = build()
    environment = UED(SameStepAutoReset(game, NUM_ENVS))
    state, _ = environment.init(jax.random.key(0))
    levels = jax.vmap(game._sample)(jax.random.split(jax.random.key(1), 3))
    state = environment.update(
        state, jax.random.key(2), theta=levels, weights=jnp.zeros(3)
    )
    assignment = jnp.arange(NUM_ENVS) % 3
    state = environment.update(state, jax.random.key(3), assign=assignment)
    idle = jnp.zeros((NUM_ENVS, *game.action_space().shape), game.action_space().dtype)
    state, (cut, after) = play(environment, state, [idle, idle])
    np.testing.assert_array_equal(cut.truncated, True)
    np.testing.assert_array_equal(after.info["theta"], assignment)
    same_leaves(
        state.env_state.level_params,
        jax.tree.map(lambda leaf: np.asarray(leaf)[assignment], levels),
    )
    starts = np.asarray(jax.tree.leaves(state.env_state)[0])
    assert len(np.unique(starts)) == NUM_ENVS


@JAXUED
def test_a_pole_terminates_when_it_falls_and_a_pendulum_truncates_at_its_time_limit():
    pole = control("CartPole")()
    state, _ = pole.init(jax.random.key(0))
    _, timesteps = play(pole, state, [jnp.int32(0)] * 60)
    done = [bool(timestep.done) for timestep in timesteps]
    ended = done.index(True)
    assert bool(timesteps[ended].terminated) and not bool(timesteps[ended].truncated)

    pendulum = control("Pendulum")()
    state, _ = pendulum.init(jax.random.key(0))
    _, timesteps = play(pendulum, state, [jnp.zeros(1)] * pendulum.time_limit())
    assert not any(bool(timestep.done) for timestep in timesteps[:-1])
    assert bool(timesteps[-1].truncated) and not bool(timesteps[-1].terminated)


def cartpole(num_envs=4):
    import gymnasium as gym
    from gymnasium.vector import AutoresetMode

    return gym.make_vec(
        "CartPole-v1",
        num_envs=num_envs,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
    )


def test_gymnasium_spaces_become_boonta_spaces():
    from gymnasium import spaces

    box = convert(spaces.Box(-1.0, 1.0, (3,), np.float64))
    assert box.shape == (3,) and box.dtype == jnp.float32
    assert convert(spaces.Discrete(5, start=2)).num_actions == 5
    assert convert(spaces.Discrete(5, start=2)).sample(jax.random.key(0)) >= 2
    assert convert(spaces.MultiDiscrete([3, 4])).num_actions == (3, 4)
    with pytest.raises(ValueError, match="Box, Discrete or MultiDiscrete"):
        convert(spaces.Dict({"position": spaces.Box(-1.0, 1.0, (3,))}))


def test_the_gymnasium_adapter_returns_exactly_what_gymnasium_returns():
    adapter = Gymnasium(cartpole)
    key = jax.random.key(0)
    seed = int(jax.random.randint(key, (), 0, jnp.iinfo(jnp.int32).max))
    reference = cartpole()
    expected, _ = reference.reset(seed=seed)

    state, timestep = adapter.init(key)
    np.testing.assert_array_equal(timestep.obs, expected)
    assert bool(timestep.terminated.all()) and not bool(timestep.truncated.any())

    ended = 0
    for step in range(60):
        action = np.full(4, step % 3 == 0, np.int32)
        state, timestep = adapter.step(jax.random.key(step), state, jnp.asarray(action))
        obs, reward, terminated, truncated, _ = reference.step(action)
        np.testing.assert_array_equal(timestep.obs, obs)
        np.testing.assert_array_equal(timestep.reward, reward)
        np.testing.assert_array_equal(timestep.terminated, terminated)
        np.testing.assert_array_equal(timestep.truncated, truncated)
        ended += int(terminated.sum())
    assert ended > 0
    adapter.close(state)
    adapter.shutdown()
    reference.close()


def test_every_init_takes_its_own_pool_and_close_gives_it_back():
    built = []

    def factory():
        built.append(cartpole())
        return built[-1]

    adapter = Gymnasium(factory)
    first, _ = adapter.init(jax.random.key(0))
    second, before = adapter.init(jax.random.key(1))
    assert int(first.handle) != int(second.handle)

    adapter.step(jax.random.key(2), first, jnp.zeros(4, jnp.int32))
    np.testing.assert_array_equal(
        adapter.busy[int(second.handle)].reset(seed=1)[0].shape, before.obs.shape
    )
    adapter.close(first)
    adapter.close(second)
    assert not adapter.busy and len(adapter.free) == 2

    for index in range(3):
        state, _ = adapter.init(jax.random.key(index))
        adapter.close(state)
    assert len(built) == 2
    adapter.shutdown()


def test_a_vector_environment_that_resets_on_the_next_step_is_refused():
    import gymnasium as gym

    with pytest.raises(AssertionError, match="SAME_STEP"):
        Gymnasium(
            lambda: gym.make_vec("CartPole-v1", num_envs=2, vectorization_mode="sync")
        )


def sokoban(**kwargs):
    pytest.importorskip("jumanji")
    from jumanji.environments.routing.sokoban.generator import SimpleSolveGenerator

    from boonta.environments import jumanji

    return jumanji.make("Sokoban-v0", generator=SimpleSolveGenerator(), **kwargs)


def test_a_jumanji_episode_opens_with_a_start_flag():
    _, timestep = sokoban().init(jax.random.key(0))
    assert bool(timestep.terminated) and not bool(timestep.truncated)


@struct.dataclass
class Grid:
    observation: jax.Array
    reward: jax.Array
    discount: jax.Array
    clock: jax.Array

    def last(self):
        return self.clock >= 2


class MiniGrid:
    def reset(self, params, key):
        return Grid(
            jnp.zeros((5, 5, 2), jnp.uint8),
            jnp.float32(0.0),
            jnp.float32(1.0),
            jnp.int32(0),
        )

    def step(self, params, grid, action):
        return grid.replace(clock=grid.clock + 1)

    def num_actions(self, params):
        return 6


def test_xland_minigrid_hands_its_wrappers_an_info_dict():
    from boonta.environments.xland_minigrid import XLandMiniGrid

    environment = LogInfo(XLandMiniGrid(MiniGrid(), params=None))
    state, timestep = environment.init(jax.random.key(0))
    assert timestep.info == {}
    _, timestep = environment.step(jax.random.key(1), state, jnp.int32(0))
    assert timestep.info == {}


def statistics_only(environment, num_envs):
    return RecordEpisodeStatistics(environment)


@pytest.mark.slow
@pytest.mark.parametrize(
    "podracer",
    [
        pytest.param(partial(zoo.online, devices=2), id="anakin"),
        pytest.param(zoo.asynchronous, id="sebulba"),
    ],
)
def test_ppo_learns_cartpole_through_gymnasium_on_every_podracer(podracer):
    environment = make("CartPole-v1", num_envs=16, vectorization_mode="sync")
    podracer = zoo.ppo(
        environment,
        num_envs=16,
        num_steps=16,
        podracer=podracer,
        wrapper=statistics_only,
    )
    state = podracer.init(jax.random.key(0))
    state, logs = podracer.train(state, jax.random.key(1), 300 * podracer.batch_size)
    returns = np.asarray(logs["episode_statistics/episode_return"])
    best = max(np.nanmean(span) for span in np.array_split(returns, 8))
    _, logs = podracer.evaluate(
        state,
        jax.random.key(2),
        500 * podracer.environment.num_envs * podracer.environment.num_agents,
    )
    podracer.close(state)
    evaluation = np.nanmean(np.asarray(logs["episode_statistics/episode_return"]))
    assert best >= 150
    assert 0 < evaluation <= 500


def test_a_gymnasium_environment_takes_its_time_limit_from_the_registered_spec():
    environment = make("CartPole-v1", num_envs=2, vectorization_mode="sync")
    assert environment.time_limit() == 500


@pytest.mark.parametrize(
    "env_id", ["Breakout-MinAtar", "CartPole-v1", "DeepSea-bsuite"]
)
def test_gymnax_observes_a_state_as_its_step_does(env_id):
    environment = environments.make(namespace="gymnax", env_id=env_id)
    state, _ = environment.init(jax.random.key(0))
    for step in range(5):
        state, timestep = environment.step(jax.random.key(step), state, jnp.int32(0))
    np.testing.assert_allclose(environment.observe(state), timestep.obs)


def optimum(env, survival):
    successor, reward, terminal = map(
        np.asarray, (env.successor, env.reward, env.terminal)
    )
    value = np.zeros(env.num_cells)
    for _ in range(20000):
        backed = reward[successor] + survival * np.where(
            terminal[successor], 0.0, value[successor]
        )
        backed = np.where(terminal, 0.0, backed.max(axis=-1))
        if np.abs(backed - value).max() < 1e-12:
            break
        value = backed
    return value


@pytest.mark.parametrize(
    "depth, num_cells, best, seed",
    [(6, 77, 5.42, 0), (6, 77, 5.42, 1), (48, 581, 27.16, 0)],
)
def test_the_chain_of_forks_has_the_size_and_best_return_of_the_paper(
    depth, num_cells, best, seed
):
    env = ChainOfForks(depth=depth, seed=seed)
    assert env.num_cells == num_cells
    assert round(float(optimum(env, 1.0 - env.hazard)[env.start]), 2) == best


def test_the_best_policy_without_hazard_collects_one_per_fork_and_the_goal():
    env = ChainOfForks(depth=6, hazard=0.0)
    value = optimum(env, 1.0)
    successor, reward = np.asarray(env.successor), np.asarray(env.reward)
    best = (reward[successor] + value[successor]).argmax(axis=-1)
    state, _ = env.init(jax.random.key(0))
    total, done = 0.0, False
    while not done:
        state, timestep = env.step(
            jax.random.key(0), state, jnp.int32(best[state.cell])
        )
        total += float(timestep.reward)
        done = bool(timestep.terminated)
    assert total == 6.0


def test_only_forks_and_dead_ends_offer_a_choice():
    env = ChainOfForks(depth=6)
    successor = np.asarray(env.successor)
    choices = np.sum(successor[:, 0] != successor[:, 1])
    assert choices == 2 * 6


def test_guess_number_points_toward_the_secret_and_ends_on_a_win():
    environment = guess_number.GuessNumber()
    state, _ = environment.init(jax.random.key(0))
    secret = int(state.secret)
    state, lower = environment.step(
        jax.random.key(1), state, jnp.int32(secret + 1 if secret < 100 else secret - 1)
    )
    assert int(lower.obs) == (
        guess_number.LOWER if secret < 100 else guess_number.HIGHER
    )
    assert not bool(lower.terminated)
    state, won = environment.step(jax.random.key(2), state, jnp.int32(secret))
    assert (
        int(won.obs) == guess_number.CORRECT
        and float(won.reward) == 1.0
        and bool(won.terminated)
    )
    _, invalid = environment.step(
        jax.random.key(3), environment.init(jax.random.key(4))[0], jnp.int32(0)
    )
    assert int(invalid.obs) == guess_number.INVALID and float(invalid.reward) == 0.0


def play_t_maze(env, key, policy):
    state, timestep = env.init(key)
    first = timestep.obs
    total, steps, done = 0.0, 0, False
    while not done:
        state, timestep = env.step(key, state, jnp.int32(policy(first, timestep.obs)))
        total += float(timestep.reward)
        steps += 1
        done = bool(timestep.terminated)
    return total, steps


@pytest.mark.parametrize("length", [1, 4, 10])
def test_remembering_the_cue_always_pays_and_takes_length_plus_one_steps(length):
    env = TMaze(length=length)
    for seed in range(8):
        total, steps = play_t_maze(
            env, jax.random.key(seed), lambda first, obs: first[:2].argmax()
        )
        assert total == 1.0
        assert steps == length + 1 == env.time_limit()


def test_the_corridor_hides_the_cue():
    env = TMaze(length=6)
    seen = {}
    for cue in (0, 1):
        state, _ = env.init(jax.random.key(0))
        state = state.replace(cue=jnp.int32(cue))
        trail = [env.observe(state)]
        for _ in range(env.length):
            state, timestep = env.step(jax.random.key(0), state, jnp.int32(0))
            trail.append(timestep.obs)
        seen[cue] = jnp.stack(trail)
    assert not jnp.array_equal(seen[0][0], seen[1][0])
    assert jnp.array_equal(seen[0][1:], seen[1][1:])


def test_a_memoryless_policy_wins_half_the_time():
    env = TMaze(length=3)
    wins = sum(
        play_t_maze(env, jax.random.key(seed), lambda first, obs: 0)[0]
        for seed in range(200)
    )
    assert 70 < wins < 130


def lines(board, piece, inarow):
    rows, columns = board.shape
    for row in range(rows):
        for column in range(columns):
            for down, across in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [
                    (row + distance * down, column + distance * across)
                    for distance in range(inarow)
                ]
                if all(
                    0 <= r < rows and 0 <= c < columns and board[r, c] == piece
                    for r, c in cells
                ):
                    return True
    return False


def connectx_reference(board, mover, column, inarow):
    board = board.copy()
    sign = np.where(np.arange(2) == mover, 1.0, -1.0)
    if board[0, column] != 0:
        return board, -sign, True, "illegal"
    rows, *_ = board.shape
    row = max(r for r in range(rows) if board[r, column] == 0)
    board[row, column] = mover + 1
    if lines(board, mover + 1, inarow):
        return board, sign, True, "win"
    full = bool(np.all(board != 0))
    return board, np.zeros(2), full, "draw" if full else "playing"


@pytest.mark.parametrize("rows, columns, inarow", [(6, 7, 4), (5, 5, 3)])
def test_random_games_follow_the_reference_rules(rows, columns, inarow):
    environment = ConnectX(rows, columns, inarow)
    step = jax.jit(environment.step)
    generator = np.random.default_rng(0)
    endings = []

    for game in range(60):
        state, timestep = environment.init(jax.random.key(game))
        board, done = np.zeros((rows, columns), np.int8), False
        while not done:
            mover = int(state.mover)
            column = int(generator.integers(columns))
            action = jnp.array([column, columns - 1 - column], jnp.int32)
            if mover == 1:
                action = action[::-1]
            board, reward, done, outcome = connectx_reference(
                board, mover, column, inarow
            )
            state, timestep = step(jax.random.key(0), state, action)

            np.testing.assert_array_equal(state.board, board)
            np.testing.assert_array_equal(timestep.reward, reward)
            np.testing.assert_array_equal(timestep.terminated, [done, done])
        endings.append(outcome)

    assert endings.count("win") > 10


def test_an_illegal_move_loses_for_the_mover():
    environment = ConnectX()
    state = ConnectXState(
        board=jnp.zeros((6, 7), jnp.int8)
        .at[:, 3]
        .set(jnp.array([1, 2, 1, 2, 1, 2], jnp.int8)),
        mover=jnp.int32(1),
    )
    state, timestep = environment.step(jax.random.key(0), state, jnp.array([0, 3]))
    np.testing.assert_array_equal(timestep.reward, [1.0, -1.0])
    assert bool(timestep.terminated.all())


def test_a_full_board_without_a_line_is_a_draw():
    pattern = np.array(
        [
            [1, 1, 2, 2, 1, 1, 0],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
        ],
        np.int8,
    )
    filled = pattern.copy()
    filled[0, 6] = 2
    assert not lines(filled, 1, 4) and not lines(filled, 2, 4)

    environment = ConnectX()
    state = ConnectXState(board=jnp.asarray(pattern), mover=jnp.int32(1))
    state, timestep = environment.step(jax.random.key(0), state, jnp.array([0, 6]))
    np.testing.assert_array_equal(timestep.reward, [0.0, 0.0])
    assert bool(timestep.terminated.all())


def test_either_seat_can_move_first_and_each_sees_its_own_pieces_first():
    environment = ConnectX()
    movers = {
        int(environment.init(jax.random.key(seed))[0].mover) for seed in range(32)
    }
    assert movers == {0, 1}

    state, timestep = environment.init(jax.random.key(0))
    np.testing.assert_array_equal(timestep.terminated, [True, True])
    mover = int(state.mover)
    state, timestep = environment.step(jax.random.key(1), state, jnp.array([2, 2]))
    board = np.asarray(timestep.obs["board"])
    assert board[mover, 5, 2, 0] == 1 and board[1 - mover, 5, 2, 1] == 1
    assert board[1 - mover, :, :, 2].all() and not board[mover, :, :, 2].any()


def test_the_mover_may_play_every_open_column_and_the_waiting_seat_only_passes():
    environment = ConnectX()
    board = (
        jnp.zeros((6, 7), jnp.int8)
        .at[:, 3]
        .set(jnp.array([1, 2, 1, 2, 1, 2], jnp.int8))
    )
    state = ConnectXState(board=board, mover=jnp.int32(1))
    mask = np.asarray(environment.observe(state)["mask"])
    np.testing.assert_array_equal(mask[1], [True, True, True, False, True, True, True])
    np.testing.assert_array_equal(
        mask[0], [True, False, False, False, False, False, False]
    )


def test_a_learner_plays_a_rival_across_a_batch_of_games():
    class Constant:
        def init(self, key, timestep):
            return None, None

        def step(self, state, carry, key, timestep, temperature=1.0):
            count, *_ = timestep.obs["board"].shape
            return state, carry, jnp.full((count,), 3, jnp.int32), {}

    environment = Vectorize(ConnectX(), 16)
    algorithm = Versus(Constant(), Uniform())
    env_state, timestep = environment.init(jax.random.key(0))
    alg_state, carry = algorithm.init(jax.random.key(0), timestep)
    assert timestep.reward.shape == (16, 2) and timestep.obs["board"].shape == (
        16,
        2,
        6,
        7,
        3,
    )

    step = jax.jit(environment.step)
    for index in range(20):
        alg_state, carry, action, _ = algorithm.step(
            alg_state, carry, jax.random.key(index), timestep
        )
        env_state, timestep = step(jax.random.key(index), env_state, action)
    assert bool(jnp.isfinite(timestep.reward).all())


def connectx_view(board, mover):
    environment = ConnectX()
    return environment.observe(
        ConnectXState(board=jnp.asarray(board, jnp.int8), mover=jnp.int32(mover))
    )


def test_negamax_takes_a_win_in_one():
    board = np.zeros((6, 7), np.int8)
    board[5, :3] = 1
    board[4, :3] = 2
    move = jax.jit(Negamax(depth=1).move)
    seen = connectx_view(board, 0)["board"][0]
    moves = {int(move(seen, jax.random.key(seed))) for seed in range(16)}
    assert moves == {3}


def test_negamax_blocks_a_win_in_one_only_when_it_looks_two_plies_ahead():
    board = np.zeros((6, 7), np.int8)
    board[5, :3] = 2
    board[5, 6] = 1
    board[4, 6] = 1
    seen = connectx_view(board, 0)["board"][0]
    move_shallow = jax.jit(Negamax(depth=1).move)
    move_deep = jax.jit(Negamax(depth=2).move)
    shallow = {int(move_shallow(seen, jax.random.key(seed))) for seed in range(16)}
    deep = {int(move_deep(seen, jax.random.key(seed))) for seed in range(16)}
    assert deep == {3} and len(shallow) > 1


BLUFFJAX = pytest.mark.skipif(missing("bluffjax"), reason="needs bluffjax")


def play_bluffjax(env, key, steps):
    state, timestep = env.init(key)
    timesteps = [timestep]
    for _ in range(steps):
        key, act_key, step_key = jax.random.split(key, 3)
        mask = env.action_mask(state)
        action = jax.random.categorical(act_key, jnp.where(mask, 0.0, -jnp.inf))
        state, timestep = env.step(step_key, state, action)
        timesteps.append(timestep)
        if bool(timestep.done.all()):
            break
    return state, timesteps


@BLUFFJAX
def test_only_the_seat_to_move_sees_its_cards_and_chooses():
    env = environments.make("bluffjax", "kuhn_poker")
    state, timestep = env.init(jax.random.key(0))
    mover = int(state.current_player_idx)
    waiting = 1 - mover
    assert timestep.obs["observation"][mover].any()
    assert not timestep.obs["observation"][waiting].any()
    assert timestep.obs["mask"][mover].all()
    assert timestep.obs["mask"][waiting].tolist() == [True, False]


@BLUFFJAX
def test_the_seat_to_move_decides_the_action():
    env = environments.make("bluffjax", "kuhn_poker")
    state, _ = env.init(jax.random.key(0))
    mover = int(state.current_player_idx)
    bet = jnp.zeros(2, jnp.int32).at[mover].set(1)
    ignored = jnp.ones(2, jnp.int32).at[mover].set(0)
    raised, _ = env.step(jax.random.key(1), state, bet)
    checked, _ = env.step(jax.random.key(1), state, ignored)
    assert int(raised.pot.sum()) == 3
    assert int(checked.pot.sum()) == 2


@BLUFFJAX
@pytest.mark.parametrize("seed", range(4))
def test_kuhn_poker_ends_zero_sum(seed):
    env = environments.make("bluffjax", "kuhn_poker")
    _, timesteps = play_bluffjax(env, jax.random.key(seed), env.time_limit())
    last = timesteps[-1]
    assert bool(last.terminated.all()) and not bool(last.truncated.any())
    total = sum(timestep.reward for timestep in timesteps)
    assert float(total.sum()) == 0.0


@BLUFFJAX
def test_a_game_cut_at_its_horizon_is_truncated():
    env = environments.make("bluffjax", "bluff", kwargs={"horizon": 4})
    _, timesteps = play_bluffjax(env, jax.random.key(0), 4)
    last = timesteps[-1]
    assert len(timesteps) == 5
    assert bool(last.truncated.all()) and not bool(last.terminated.any())


@BLUFFJAX
def test_simultaneous_games_take_every_seat_action():
    env = environments.make("bluffjax", "goofspiel")
    state, timestep = env.init(jax.random.key(0))
    assert timestep.obs["mask"].all()
    action = jnp.array([12, 0], jnp.int32)
    state, _ = env.step(jax.random.key(1), state, action)
    mask = env.action_mask(state)
    assert not bool(mask[0, 12]) and not bool(mask[1, 0])


@BLUFFJAX
def test_spaces_match_what_the_game_emits():
    for name in ("kuhn_poker", "goofspiel", "werewolf"):
        env = environments.make("bluffjax", name)
        _, timestep = env.init(jax.random.key(0))
        spaces = env.observation_space()
        assert timestep.obs["observation"].shape == spaces["observation"].shape
        assert timestep.obs["mask"].shape == spaces["mask"].shape


MAPOX = pytest.mark.skipif(missing("mapox"), reason="needs mapox")
MAPOX_AGENTS, MAPOX_LENGTH = 2, 32


@pytest.fixture(scope="module")
def mapox_env():
    return environments.make(
        "mapox",
        "find_return",
        kwargs={"num_agents": MAPOX_AGENTS, "length": MAPOX_LENGTH},
    )


@MAPOX
def test_observations_rewards_and_masks_follow_the_declared_spaces(mapox_env):
    spaces, action_space = mapox_env.observation_space(), mapox_env.action_space()
    state, timestep = mapox_env.init(jax.random.key(0))
    step = jax.jit(mapox_env.step)
    assert timestep.terminated.all() and not timestep.truncated.any()
    assert action_space.shape == (MAPOX_AGENTS,) and action_space.num_actions > 1

    for index in range(5):
        for name, space in spaces.items():
            assert timestep.obs[name].shape == space.shape
            assert timestep.obs[name].dtype == space.dtype
        assert timestep.obs["mask"].any(axis=-1).all()
        assert (
            timestep.reward.shape == (MAPOX_AGENTS,)
            and timestep.reward.dtype == jnp.float32
        )
        key = jax.random.key(index)
        state, timestep = step(key, state, action_space.sample(key))


@MAPOX
def test_an_episode_ends_exactly_at_the_declared_horizon_and_a_new_one_starts(
    mapox_env,
):
    state, timestep = mapox_env.init(jax.random.key(0))
    step = jax.jit(mapox_env.step)
    ends = []

    for index in range(mapox_env.time_limit() + 1):
        state, timestep = step(
            jax.random.key(index), state, jnp.zeros((MAPOX_AGENTS,), jnp.int32)
        )
        assert not timestep.truncated.any()
        ends.append(bool(timestep.terminated.all()))

    assert ends == [False] * (mapox_env.time_limit() - 1) + [True, False]


pokemon = gb.pokemon_red
ROM = gb.ROMS / "pokemon_red.gb"
needs_rom = pytest.mark.skipif(not ROM.exists(), reason=f"no Pokemon Red ROM at {ROM}")
START = gb.START_STATES / "pokemon_red.bin"
LEADER, STARTER = pokemon.LEADER_LEVELS, pokemon.STARTER_LEVEL


def mon(level=STARTER, experience=0, health=1, full=1):
    return level, experience, health, full


def ram(
    party=(),
    size=None,
    badges=0,
    flags=(),
    owned=(),
    place="REDS_HOUSE_2F",
    at=(3, 6),
    menu=False,
):
    image = np.zeros(gb.RAM_SIZE, np.uint8)

    def put(address, value, width=1):
        start = address - gb.RAM_BASE
        image[start : start + width] = list(int(value).to_bytes(width, "big"))

    def raise_bits(address, bits):
        for bit in bits:
            image[address - gb.RAM_BASE + bit // 8] |= 1 << bit % 8

    put(pokemon.PARTY_SIZE, len(party) if size is None else size)
    for slot, (level, experience, health, full) in enumerate(party):
        put(pokemon.LEVELS[slot], level)
        put(pokemon.EXPERIENCE[slot], experience, 3)
        put(pokemon.HEALTH[slot], health, 2)
        put(pokemon.MAX_HEALTH[slot], full, 2)
    put(pokemon.BADGES, badges)
    put(pokemon.MAP, pokemon.NAMES.index(place))
    put(pokemon.X, at[0])
    put(pokemon.Y, at[1])
    if menu:
        put(pokemon.TILEMAP + 10, pokemon.BORDER_CORNER)
        put(pokemon.TILEMAP + 11, pokemon.BORDER_EDGE)
    raise_bits(pokemon.EVENTS[0], flags)
    raise_bits(pokemon.OWNED[0], owned)
    return jnp.asarray(image)


@pytest.fixture
def pay(monkeypatch):
    def play_ram(rams, **weights):
        start, *later = rams
        script = iter(later)
        frame = np.zeros((4, 4), np.uint8)
        monkeypatch.setattr(
            gb,
            "advancer",
            lambda pool: lambda emulator, action: (emulator, frame, next(script)),
        )
        env = gb.GameBoy(
            SimpleNamespace(close=lambda: None),
            (np.zeros(1, np.uint8), frame, start),
            pokemon,
            **weights,
        )
        state, _ = env.init(jax.random.key(0))
        timesteps = []
        for _ in later:
            state, timestep = env.step(jax.random.key(0), state, jnp.int32(0))
            timesteps.append(timestep)
        return timesteps

    return play_ram


@pytest.mark.parametrize(
    "image, expected",
    [
        pytest.param(ram(), 0, id="no party"),
        pytest.param(
            ram([mon(5), mon(30)]),
            5 + LEADER[0] - STARTER,
            id="capped at the first leader",
        ),
        pytest.param(
            ram([mon(5), mon(30)], badges=0b11),
            5 + LEADER[2] - STARTER,
            id="a badge lifts the cap",
        ),
        pytest.param(
            ram([mon(5), mon(5)], badges=0b11), 5, id="under the cap pays as it is"
        ),
        pytest.param(
            ram([mon(10), mon(3)]), 10 + 3 - STARTER, id="a catch pays its level"
        ),
        pytest.param(
            ram([mon(5), mon(30), mon(99)], size=2),
            5 + LEADER[0] - STARTER,
            id="beyond the party",
        ),
    ],
)
def test_leveling_counts_party_levels_up_to_the_next_leaders_cap(image, expected):
    assert int(pokemon.leveling(image)) == expected


@pytest.mark.parametrize(
    "image, expected",
    [
        pytest.param(
            ram([mon(experience=1000), mon(experience=300)]), 1300, id="the whole party"
        ),
        pytest.param(
            ram([mon(experience=1000), mon(experience=300)], size=1),
            1000,
            id="beyond the party",
        ),
        pytest.param(
            ram([mon(experience=0xFFFFFF)]),
            LEADER[0] ** 3,
            id="an impossible read clamps",
        ),
        pytest.param(
            ram([mon(experience=2959)]), LEADER[0] ** 3, id="clamped without a badge"
        ),
        pytest.param(
            ram([mon(experience=2959)], badges=0b1),
            2959,
            id="a badge lifts the ceiling",
        ),
    ],
)
def test_experience_counts_each_member_up_to_the_cube_of_the_next_leaders_level(
    image, expected
):
    assert float(pokemon.earned(image)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "party, vitality, fainted",
    [
        pytest.param([], 0.0, False, id="no party"),
        pytest.param(
            [mon(health=10, full=20), mon(health=5, full=20)], 15 / 40, False, id="hurt"
        ),
        pytest.param(
            [mon(health=10, full=20), mon(health=0, full=20)],
            10 / 40,
            False,
            id="one down",
        ),
        pytest.param(
            [mon(health=0, full=20), mon(health=0, full=20)], 0.0, True, id="all down"
        ),
    ],
)
def test_vitality_is_the_party_health_fraction_and_fainting_needs_every_member_down(
    party, vitality, fainted
):
    assert float(pokemon.vitality(ram(party))) == pytest.approx(vitality)
    assert bool(pokemon.fainted(ram(party))) == fainted


@pytest.mark.parametrize(
    "party, owned, expected",
    [
        pytest.param([], (0, 2, 28), 0, id="no party"),
        pytest.param([mon()], (0, 2, 28), 3, id="a party"),
        pytest.param([mon()], (0, 2, 28, *range(144, 152)), 11, id="the last byte"),
    ],
)
def test_caught_counts_owned_species_only_once_the_party_exists(party, owned, expected):
    assert int(pokemon.caught(ram(party, owned=owned))) == expected


def test_a_place_is_the_loaded_map_alone():
    names = ("REDS_HOUSE_2F", "REDS_HOUSE_1F", "ROUTE_1")
    places = [int(pokemon.place(ram(place=name))) for name in names]
    assert len(set(places)) == len(names)
    assert all(0 <= place < pokemon.NUM_MAPS for place in places)
    assert (
        int(pokemon.place(ram(place=names[0], badges=0b11, flags=(1, 2)))) == places[0]
    )


@pytest.mark.parametrize(
    "place, size",
    [
        ("PALLET_TOWN", 1.0),
        ("ROUTE_1", 2.0),
        ("VIRIDIAN_CITY", 4.0),
        ("REDS_HOUSE_2F", 64 / 360),
    ],
)
def test_a_map_is_sized_against_pallet_town(place, size):
    assert float(pokemon.extent(ram(place=place))) == pytest.approx(size)


@pytest.mark.parametrize(
    "fresh, gained, accepted",
    [
        pytest.param(
            jnp.zeros(78, jnp.uint32).at[3].set(0b101), 2, True, id="a normal gain"
        ),
        pytest.param(
            jnp.zeros(78, jnp.uint32).at[0].set((1 << gb.BURST) - 1),
            gb.BURST,
            True,
            id="the largest burst",
        ),
        pytest.param(
            jnp.zeros(78, jnp.uint32).at[0].set((1 << (gb.BURST + 1)) - 1),
            0,
            False,
            id="one bit too many",
        ),
        pytest.param(
            jnp.full(78, 0xFFFFFFFF, jnp.uint32), 0, False, id="a corrupt read"
        ),
    ],
)
def test_sifting_flags_pays_a_normal_gain_and_refuses_a_corrupt_burst(
    fresh, gained, accepted
):
    held = jnp.zeros(78, jnp.uint32)
    kept, paid = gb.sift(held, fresh)
    assert float(paid) == gained
    np.testing.assert_array_equal(kept, fresh if accepted else held)


@pytest.mark.parametrize(
    "weights, rams, paid",
    [
        pytest.param(
            {"flag_reward": 1.0},
            [
                ram(),
                ram(flags=(0, 1)),
                ram(flags=(0, 1, 2)),
                ram(flags=(0,)),
                ram(flags=(0, 1)),
            ],
            [2.0, 1.0, 0.0, 0.0],
            id="flags",
        ),
        pytest.param(
            {"flag_reward": 1.0},
            [ram(), ram(flags=range(gb.BURST + 1)), ram(flags=(0,))],
            [0.0, 1.0],
            id="a corrupt burst of flags",
        ),
        pytest.param(
            {"level_reward": 1.0},
            [ram([mon(5)]), ram([mon(7)]), ram([mon(6)]), ram([mon(8)])],
            [2.0, 0.0, 1.0],
            id="levels",
        ),
        pytest.param(
            {"experience_reward": 0.01},
            [
                ram([mon(experience=100)]),
                ram([mon(experience=600)]),
                ram([mon(experience=400)]),
                ram([mon(experience=2000)]),
            ],
            [5.0, 0.0, 14.0],
            id="experience",
        ),
        pytest.param(
            {"catch_reward": 1.0},
            [
                ram([mon()], owned=(0,)),
                ram([mon()], owned=(0, 1, 2)),
                ram([mon()], owned=(0,)),
            ],
            [2.0, 0.0],
            id="catches",
        ),
    ],
)
def test_progress_is_paid_once_and_a_loss_is_never_refunded(pay, weights, rams, paid):
    rewards = [float(timestep.reward) for timestep in pay(rams, **weights)]
    np.testing.assert_allclose(rewards, paid, rtol=1e-5)


@pytest.mark.parametrize(
    "weights, rams, paid",
    [
        pytest.param(
            {"map_reward": 1.0},
            [
                ram(place="REDS_HOUSE_2F"),
                ram(place="ROUTE_1"),
                ram(place="REDS_HOUSE_2F"),
                ram(place="ROUTE_1"),
            ],
            [2.0, 0.0, 0.0],
            id="a place",
        ),
        pytest.param(
            {"map_reward": 1.0},
            [
                ram(place="REDS_HOUSE_2F"),
                ram(place="ROUTE_1"),
                ram(place="ROUTE_1", flags=(0,)),
                ram(place="REDS_HOUSE_2F"),
            ],
            [2.0, 0.0, 64 / 360],
            id="a place after a new flag",
        ),
        pytest.param(
            {"tile_reward": 1.0},
            [ram(at=(3, 6)), ram(at=(3, 7)), ram(at=(3, 6)), ram(at=(3, 7))],
            [1.0, 0.0, 0.0],
            id="a tile",
        ),
    ],
)
def test_a_place_or_tile_pays_its_first_visit_and_a_new_flag_starts_the_count_over(
    pay, weights, rams, paid
):
    rewards = [float(timestep.reward) for timestep in pay(rams, **weights)]
    np.testing.assert_allclose(rewards, paid, rtol=1e-5)


@pytest.mark.parametrize(
    "rams, paid",
    [
        pytest.param(
            [
                ram([mon(health=10, full=20)]),
                ram([mon(health=0, full=20)]),
                ram([mon(health=0, full=20)]),
            ],
            [-1.0, 0.0],
            id="a blackout costs once",
        ),
        pytest.param(
            [ram(), ram(menu=True), ram(menu=True), ram()],
            [-0.5, -0.5, 0.0],
            id="the menu costs each step it is open",
        ),
        pytest.param(
            [
                ram([mon(health=10, full=20)]),
                ram([mon(health=0, full=20)]),
                ram([mon(health=20, full=20)]),
                ram([mon(health=10, full=20)]),
                ram([mon(health=20, full=20)]),
            ],
            [-1.0, 0.0, 0.0, 0.5],
            id="a revive after a blackout pays no heal",
        ),
        pytest.param(
            [
                ram(),
                ram([mon(health=20, full=20)]),
                ram([mon(health=12, full=20)]),
                ram([mon(health=20, full=20)]),
            ],
            [0.0, 0.0, 0.4],
            id="the starter is neither a heal nor a death",
        ),
        pytest.param(
            [
                ram([mon(health=5, full=10)]),
                ram([mon(health=5, full=10), mon(health=10, full=10)]),
            ],
            [0.0],
            id="a catch pays no heal",
        ),
    ],
)
def test_penalties_and_heals_follow_the_party_without_ending_the_episode(
    pay, rams, paid
):
    timesteps = pay(rams, faint_penalty=1.0, heal_reward=1.0, menu_penalty=0.5)
    np.testing.assert_allclose(
        [float(timestep.reward) for timestep in timesteps], paid, rtol=1e-5
    )
    assert not any(
        bool(timestep.terminated or timestep.truncated) for timestep in timesteps
    )


@pytest.fixture(scope="module")
def pokemon_env():
    if not START.exists():
        pytest.skip(
            f"no opening state at {START}; make it with hangar/scripts/opening_pokemon_red.py"
        )
    held = gb.make(
        "pokemon_red", num_envs=1, num_threads=1, menu_penalty=0.01, tile_reward=1.0
    )
    yield held
    held.pool.close()


@needs_rom
def test_the_opening_state_is_the_players_room_without_events(pokemon_env):
    state, timestep = pokemon_env.init(jax.random.key(0))
    assert int(pokemon.map_id(state.ram)) == pokemon.NAMES.index("REDS_HOUSE_2F")
    assert set(timestep.info) == set(pokemon.KEYS)
    assert all(bool(jnp.isfinite(value)) for value in timestep.info.values())
    assert float(timestep.info["events"]) == 0.0
    assert float(timestep.info["maps"]) == 1.0 and float(timestep.info["tiles"]) == 1.0


@needs_rom
def test_a_held_state_continues_the_same_trajectory(pokemon_env):
    key = jax.random.key(1)
    state, _ = pokemon_env.init(key)
    held, actions = (
        [state],
        jax.random.randint(key, (6,), 0, pokemon_env.pool.num_actions),
    )
    for action in actions:
        state, _ = pokemon_env.step(key, state, action)
        held.append(state)
    again, _ = pokemon_env.step(key, held[3], actions[3])
    np.testing.assert_array_equal(again.emulator, held[4].emulator)
    np.testing.assert_array_equal(again.ram, held[4].ram)


@needs_rom
def test_random_play_raises_no_emulator_errors(pokemon_env):
    key = jax.random.key(4)
    state, _ = pokemon_env.init(key)
    assert pokemon_env.pool.state_size < 65536
    for _ in range(200):
        key, k = jax.random.split(key)
        state, _ = pokemon_env.step(
            k, state, jax.random.randint(k, (), 0, pokemon_env.pool.num_actions)
        )
    assert pokemon_env.pool.errors() == 0


@needs_rom
def test_the_start_button_opens_a_menu_the_penalty_sees_and_b_closes_it(pokemon_env):
    key = jax.random.key(0)
    state, _ = pokemon_env.init(key)
    assert int(pokemon.menu(state.ram)) == 0
    opened, timestep = pokemon_env.step(
        key, state, jnp.int32(gb.ACTIONS.index("start"))
    )
    assert int(pokemon.menu(opened.ram)) == 1
    assert float(timestep.reward) == pytest.approx(-0.01)
    closed, timestep = pokemon_env.step(key, opened, jnp.int32(gb.ACTIONS.index("b")))
    assert int(pokemon.menu(closed.ram)) == 0
    assert float(timestep.reward) == 0.0


@needs_rom
def test_walking_one_tile_down_and_back_pays_the_new_tile_once(pokemon_env):
    key = jax.random.key(0)
    state, _ = pokemon_env.init(key)
    moved, first = pokemon_env.step(key, state, jnp.int32(gb.ACTIONS.index("down")))
    back, second = pokemon_env.step(key, moved, jnp.int32(gb.ACTIONS.index("up")))
    assert float(first.reward) == 1.0 and float(second.reward) == 0.0
    assert (
        int(pokemon.walk(moved.ram))
        != int(pokemon.walk(state.ram))
        == int(pokemon.walk(back.ram))
    )
