from dataclasses import dataclass
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from hydra.utils import instantiate
from omegaconf import OmegaConf

from boonta.algorithms.sac import SAC, SACConfig
from boonta.artisans import Checkpointer
from boonta.curricula import league
from boonta.curricula.league import MainExploiter, MainPlayer
from boonta.environments.environment import Environment
from boonta.environments.spaces import Space
from boonta.loggers.orbax import OrbaxLogger
from boonta.networks import Network, SquashedGaussian
from boonta.networks.layers import Parameter
from boonta.podracers import anakin
from boonta.utils import Timestep, load_checkpoint, mesh
from tests import zoo

@struct.dataclass(frozen=True)
class SkillState:
    params: jax.Array
    step: jax.Array


@dataclass
class SkillAlgorithm:
    delta: float = 1.0

    def init(self, key, timestep):
        return (
            SkillState(
                params=jnp.zeros((1,), jnp.float32),
                step=jnp.array(0, jnp.int32),
            ),
            None,
        )

    def step(self, state, carry, key, timestep, temperature=1.0):
        batch = timestep.terminated.shape[0]
        action = jnp.broadcast_to(state.params, (batch, 1))
        return state, carry, action, {}

    def update(self, state, key, transitions):
        return state.replace(params=state.params + self.delta)


def skill_initialize(key, timestep):
    return jnp.zeros((1,), jnp.float32), None


def skill_play(carry, params, joint, key, temperature):
    batch = joint.terminated.shape[0]
    return carry, jnp.broadcast_to(params, (batch, 1))


@struct.dataclass(frozen=True)
class DuelState:
    clock: jax.Array


class DuelEnv(Environment):
    num_agents = 2

    def __init__(self, num_envs: int, horizon: int = 2):
        self.num_envs = num_envs
        self.horizon = horizon

    def observation_space(self):
        return Space(shape=(1,), dtype=jnp.float32, low=jnp.zeros((1,)), high=jnp.ones((1,)))

    def action_space(self):
        return Space(shape=(2,), dtype=jnp.float32, low=-jnp.ones((2,)), high=jnp.ones((2,)))

    def _timestep(self, action, done):
        margin = jnp.tanh(action[..., 0] - action[..., 1])
        reward = jnp.where(
            done[:, None],
            jnp.stack([margin, -margin], axis=-1),
            jnp.zeros((self.num_envs, 2), jnp.float32),
        )
        flags = jnp.stack([done, done], axis=-1)
        return Timestep(
            obs=jnp.zeros((self.num_envs, 1), jnp.float32),
            action=action,
            reward=reward,
            terminated=flags,
            truncated=jnp.zeros_like(flags),
            info=None,
        )

    def init(self, key):
        clock = jnp.zeros((self.num_envs,), jnp.int32)
        return DuelState(clock), self._timestep(
            jnp.zeros((self.num_envs, 2), jnp.float32),
            jnp.zeros((self.num_envs,), bool),
        )

    def step(self, key, state, action):
        clock = state.clock + 1
        done = clock >= self.horizon
        return DuelState(jnp.where(done, 0, clock)), self._timestep(action, done)


def _build_duel(learners, num_envs=16, capacity=8, references=(), oracle=None, **kwargs):
    jax.set_mesh(mesh(1))
    roster, env, pit, lap = league.make(
        oracle or SkillAlgorithm(),
        DuelEnv(num_envs=num_envs, horizon=2),
        learners=learners,
        play=skill_play,
        initialize=skill_initialize,
        capacity=capacity,
        references=references,
        seat=lambda leaf: jnp.take(leaf, 0, axis=-1),
        join=lambda a, r: jnp.concatenate([a, r], axis=-1),
        **kwargs,
    )
    config = anakin.AnakinConfig(rollout_length=4)
    return anakin.Anakin(config, roster, env, pit=pit, lap=lap)


def test_event_driven_ewma_never_decays_unplayed_and_counts_self_play_once():
    podracer = _build_duel(
        [MainPlayer(self_play_probability=1.0)],
        num_envs=8,
        capacity=4,
        lanes=2,
        window=10.0,
        references=[jnp.array([-5.0], jnp.float32)],
    )
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[0, 1].set(0.85),
        num_games=state.pit_state.num_games.at[0, 1].set(4.0),
    )
    state = state.replace(pit_state=pit)

    state, _ = podracer.train(state, jax.random.key(1), 1)
    pit = state.pit_state
    assert float(pit.winrates[0, 1]) == pytest.approx(0.85, abs=1e-6)
    assert float(pit.num_games[0, 1]) == pytest.approx(4.0, abs=1e-6)
    assert float(pit.num_games[0, 0]) == pytest.approx(10.0, abs=1e-6)
    assert float(pit.winrates[0, 0]) == pytest.approx(0.5, abs=1e-5)


def test_stale_mask_discards_interrupted_episodes_after_swap():
    podracer = _build_duel([MainPlayer()], num_envs=8, capacity=4, lanes=1, window=100.0)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        opponents=jnp.array([[1]], jnp.int32),
        episode_returns=jnp.full((8, 1, 1), jnp.nan, jnp.float32),
    )
    rewards = jnp.stack([jnp.full((8,), -1.0), jnp.full((8,), 1.0)], axis=0)
    done = jnp.ones((2, 8), bool)
    pit, lane_outcomes, lane_num_episodes = pit.record(rewards, done, window=100.0)
    assert float(lane_num_episodes[0, 0]) == pytest.approx(8.0)
    assert float(lane_outcomes[0, 0]) == pytest.approx(8.0)
    assert bool(jnp.all(jnp.isfinite(pit.episode_returns)))
    assert float(pit.winrates[0, 1]) == pytest.approx(1.0)


def test_main_player_match_mixes_self_play_and_pfsp():
    role = MainPlayer(self_play_probability=0.35, max_rounds=10)
    winrates = jnp.array([0.5, 0.5, 0.0, 0.0], jnp.float32)
    valid = jnp.array([True, True, False, False])
    probs = role.match(winrates, valid, 0)
    assert float(probs.sum()) == pytest.approx(1.0)
    assert float(probs[0]) == pytest.approx(0.35 + 0.65 * 0.5)
    assert float(probs[1]) == pytest.approx(0.65 * 0.5)
    assert float(probs[2]) == 0.0


def test_exploiter_reset_clears_winrate_and_does_not_retrigger_threshold():
    learners = [
        MainPlayer(max_rounds=100),
        MainExploiter(min_winrate=0.65, max_rounds=100, min_games=4.0),
    ]
    podracer = _build_duel(
        learners,
        num_envs=16,
        capacity=8,
        lanes=2,
        match_interval=1,
        window=20.0,
        oracle=SkillAlgorithm(delta=0.0),
    )
    state = podracer.init(jax.random.key(0))
    alg = state.algorithm_state.algorithm_states
    params = alg.params.at[1].set(5.0)
    state = state.replace(
        algorithm_state=state.algorithm_state.replace(
            algorithm_states=alg.replace(params=params)
        )
    )
    state, logs1 = podracer.train(state, jax.random.key(1), 1)
    assert float(logs1["learner_1/num_admitted"][0]) == 1.0
    assert float(state.algorithm_state.algorithm_states.params[1, 0]) == pytest.approx(0.0)
    assert float(state.pit_state.winrates[1, 0]) == pytest.approx(0.5)
    assert float(state.pit_state.num_games[1, 0]) == pytest.approx(0.0)
    assert not bool(state.pit_state.resets.any())

    state, logs2 = podracer.train(state, jax.random.key(2), 3)
    assert float(np.asarray(logs2["learner_1/num_admitted"]).sum()) == 0.0


def test_live_only_min_winrate_requires_all_live_targets():
    learners = [
        MainPlayer(max_rounds=100),
        MainPlayer(max_rounds=100),
        MainExploiter(targets=(0, 1), min_winrate=0.65, max_rounds=None, min_games=5.0),
    ]
    podracer = _build_duel(learners, num_envs=24, capacity=8, lanes=2)
    state = podracer.init(jax.random.key(0))
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[2, 0].set(0.9),
        num_games=state.pit_state.num_games.at[2, 0].set(10.0),
    )
    valid = jnp.arange(8) < pit.num_policies
    probs = learners[2].match(pit.winrates[2], valid, 2)
    assert not bool(learners[2].admit(probs, pit.winrates[2], pit.num_games[2], jnp.int32(1)))
    pit = pit.replace(
        winrates=pit.winrates.at[2, 1].set(0.75),
        num_games=pit.num_games.at[2, 1].set(10.0),
    )
    probs = learners[2].match(pit.winrates[2], valid, 2)
    assert bool(learners[2].admit(probs, pit.winrates[2], pit.num_games[2], jnp.int32(1)))


def test_archive_eviction_preserves_pinned_and_clears_overwritten_column():
    podracer = _build_duel(
        [MainPlayer(self_play_probability=0.5, max_rounds=1)],
        num_envs=8,
        capacity=4,
        lanes=2,
        match_interval=1,
        references=[jnp.array([-99.0], jnp.float32)],
    )
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 2)
    assert int(state.pit_state.num_policies) == 4
    pit = state.pit_state.replace(
        winrates=state.pit_state.winrates.at[0, 2].set(0.95).at[0, 3].set(0.20),
        num_games=state.pit_state.num_games.at[0, 2].set(20.0).at[0, 3].set(20.0),
    )
    state = state.replace(pit_state=pit)

    state, logs = podracer.train(state, jax.random.key(2), 1)
    assert float(logs["learner_0/num_admitted"][0]) == 1.0
    assert float(state.pit_state.params[1, 0]) == pytest.approx(-99.0)
    assert float(state.pit_state.winrates[0, 2]) == pytest.approx(0.5)
    assert float(state.pit_state.num_games[0, 2]) == pytest.approx(0.0)
    assert float(state.pit_state.num_games[0, 3]) >= 20.0


def test_league_config_instantiates_the_learners_it_is_given():
    config = OmegaConf.load(Path(__file__).parents[1] / "hangar/config/curriculum/league.yaml")
    config.learners = [
        {"_target_": "boonta.curricula.league.MainPlayer"},
        {"_target_": "boonta.curricula.league.MainExploiter"},
    ]
    make = instantiate(config)
    assert make.func is league.make
    learners = make.keywords["learners"]
    assert isinstance(learners[0], MainPlayer)
    assert isinstance(learners[1], MainExploiter)


@struct.dataclass
class TwoAgentSlabState:
    clock: jax.Array


class TwoAgentSlab(Environment):
    num_agents = 2

    def __init__(self, num_envs: int, horizon: int = 8):
        self.num_envs = num_envs
        self.horizon = horizon

    def observation_space(self):
        return Space(
            shape=(2, 4), dtype=jnp.float32, low=jnp.full((2, 4), -2.0), high=jnp.full((2, 4), 2.0)
        )

    def action_space(self):
        return Space(shape=(2, 2), dtype=jnp.float32, low=-jnp.ones((2, 2)), high=jnp.ones((2, 2)))

    def init(self, key):
        zeros_obs = jnp.zeros((self.num_envs, 2, 4), jnp.float32)
        zeros_act = jnp.zeros((self.num_envs, 2, 2), jnp.float32)
        zeros_r = jnp.zeros((self.num_envs, 2), jnp.float32)
        flags = jnp.zeros((self.num_envs, 2), jnp.bool_)
        return TwoAgentSlabState(jnp.zeros((self.num_envs,), jnp.int32)), Timestep(
            obs=zeros_obs,
            action=zeros_act,
            reward=zeros_r,
            terminated=flags,
            truncated=flags,
            info={"violations": jnp.zeros((self.num_envs, 2, 2), jnp.float32)},
        )

    def step(self, key, state, action):
        clock = state.clock + 1
        done = clock >= self.horizon
        margin = jnp.tanh(action[:, 0, 0] - action[:, 1, 0])
        reward = jnp.where(
            done[:, None],
            jnp.stack([margin, -margin], axis=-1),
            jnp.zeros((self.num_envs, 2), jnp.float32),
        )
        violations = (jnp.abs(action) > 0.7).astype(jnp.float32)
        next_clock = jnp.where(done, jnp.int32(0), clock)
        obs = jnp.broadcast_to((next_clock / self.horizon)[:, None, None], (self.num_envs, 2, 4))
        term = jnp.broadcast_to(done[:, None], (self.num_envs, 2))
        return TwoAgentSlabState(next_clock), Timestep(
            obs=obs,
            action=action,
            reward=reward,
            terminated=term,
            truncated=jnp.zeros_like(term),
            info={"violations": violations},
        )


def _build_sac_league(num_envs: int):
    envs_per_learner = num_envs // 2
    actor = Network(feature_extractor=zoo.encoder(), head=SquashedGaussian(nn.Dense(4)))
    algorithm = SAC(
        cfg=SACConfig(updates_per_step=1, gamma=0.95, tau=0.1, target_entropy=-2.0),
        actor=actor,
        critic=zoo.critics(),
        alpha=Parameter(),
        buffer=zoo.transitions(envs_per_learner, capacity=128, batch_size=16),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        alpha_optimizer=optax.adam(1e-3),
    )

    seat = lambda leaf: jnp.take(leaf, 0, axis=1)
    join = lambda action, rival: jnp.stack([action, rival], axis=1)
    narrow = lambda joint: joint.replace(
        obs=seat(joint.obs),
        action=seat(joint.action),
        reward=seat(joint.reward),
        terminated=seat(joint.terminated),
        truncated=seat(joint.truncated),
        info=jax.tree.map(seat, joint.info),
    )
    template = actor.init(jax.random.key(0), jnp.zeros((1, 4)), temperature=0.0)
    learners = [
        MainPlayer(max_rounds=2),
        MainExploiter(max_rounds=2, min_winrate=None),
    ]
    roster, env, pit, lap = league.make(
        algorithm,
        TwoAgentSlab(num_envs=num_envs),
        learners=learners,
        play=lambda carry, params, joint, key, temp: (
            carry,
            actor.apply(params, joint.obs[:, 1, :], temperature=0.0).sample(seed=key),
        ),
        initialize=lambda key, joint: (
            actor.init(key, joint.obs[:, 1, :], temperature=0.0),
            None,
        ),
        capacity=8,
        lanes=2,
        match_interval=2,
        references=["stationary"],
        load=lambda ckpt: jax.tree.map(jnp.zeros_like, template),
        seat=seat,
        join=join,
        narrow=narrow,
        temperature=0.0,
    )
    jax.set_mesh(mesh(1))
    config = anakin.AnakinConfig(rollout_length=4)
    return anakin.Anakin(config, roster, env, pit=pit, lap=lap)


def test_league_multi_lane_with_sac_and_checkpoint_roundtrip(tmp_path):
    train_podracer = _build_sac_league(num_envs=16)
    state = train_podracer.init(jax.random.key(0))
    assert int(state.pit_state.num_policies) == 3
    assert state.pit_state.opponents.shape == (2, 2)
    assert state.pit_state.params["params"]["head"]["kernel"].dtype == jnp.float32

    state, logs = train_podracer.train(state, jax.random.key(1), 6)
    _, eval_logs = train_podracer.evaluate(state, jax.random.key(2), 8)
    train_podracer.close(state)

    assert int(state.pit_state.num_policies) > 3
    w = np.asarray(state.pit_state.winrates)
    assert np.all(np.isfinite(w)) and np.all((w >= 0.0) & (w <= 1.0))
    assert float(np.asarray(logs["learner_1/num_admitted"]).sum()) >= 1.0

    logger = OrbaxLogger(str(tmp_path / "ckpts"), best=False)
    ckpt_art = Checkpointer(fields=("algorithm_state", "pit_state")).craft(
        jax.random.key(0), train_podracer, state, {}
    )
    logger.log_artifact(ckpt_art, step=100)
    logger.finish()

    eval_podracer = _build_sac_league(num_envs=16)
    eval_init = eval_podracer.init(jax.random.key(3))
    restored = load_checkpoint(str(tmp_path / "ckpts" / "latest" / "100"), eval_init)
    _, eval_logs2 = eval_podracer.evaluate(restored, jax.random.key(4), 8)
    eval_podracer.close(restored)

    np.testing.assert_allclose(
        np.asarray(restored.algorithm_state.algorithm_states.params["params"]["head"]["kernel"]),
        np.asarray(state.algorithm_state.algorithm_states.params["params"]["head"]["kernel"]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(restored.pit_state.winrates),
        np.asarray(state.pit_state.winrates),
        atol=1e-6,
    )


def test_main_exploiter_reset_clones_full_target_state_and_empties_buffers():
    podracer = _build_sac_league(num_envs=16)
    state = podracer.init(jax.random.key(0))
    state, _ = podracer.train(state, jax.random.key(1), 3)
    before = state.algorithm_state.algorithm_states
    assert int(before.buffer_state.current_index[0]) > 0
    assert int(before.buffer_state.current_index[1]) > 0

    diverged = before.replace(
        critic_params=jax.tree.map(
            lambda x: x.at[0].add(3.0).at[1].add(-3.0), before.critic_params
        ),
    )
    state = state.replace(
        algorithm_state=state.algorithm_state.replace(algorithm_states=diverged)
    )
    state, logs = podracer.train(state, jax.random.key(2), 1)
    assert float(logs["learner_1/num_admitted"][0]) == 1.0

    after = state.algorithm_state.algorithm_states
    for main, exploiter in zip(
        jax.tree.leaves(jax.tree.map(lambda x: x[0], after.critic_params)),
        jax.tree.leaves(jax.tree.map(lambda x: x[1], after.critic_params)),
    ):
        np.testing.assert_allclose(np.asarray(exploiter), np.asarray(main), atol=1e-6)
    assert int(after.buffer_state.current_index[1]) == 0
    assert not bool(after.buffer_state.is_full[1])
    assert bool(after.buffer_state.is_full[0])
    podracer.close(state)


def test_a_league_state_offers_trueskill_one_subject_per_role():
    pytest.importorskip("trueskill")
    from boonta.artisans import TrueSkill

    podracer = _build_duel([MainPlayer(), MainExploiter()], num_envs=16)
    state = podracer.init(jax.random.key(0))
    subjects = TrueSkill(player=None, opponents={}).subjects(state)
    assert sorted(subjects) == ["role:0", "role:1"]
