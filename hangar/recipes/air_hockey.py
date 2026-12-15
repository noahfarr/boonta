"""What the black-box air hockey recipes share: the challenge's constants, raw actions, each seat's
centralized observation, and the evaluation against the challenge's pool of agents."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from boonta.artifacts import Artifact, Metrics
from boonta.environments.spaces import Space
from boonta.environments.wrappers.wrapper import Wrapper

# the challenge's observation of one seat, and how many steps the rules count penalties over
OBSERVATION = 23
BLOCK = 500
FULL_JOINTS = 7
# the rules' penalty for breaking joint position, joint velocity, end effector and link limits
PENALTY_WEIGHTS = (2.0, 1.0, 3.0, 3.0)


class RawActions(Wrapper):
    """Maps actions in [-1, 1] onto the declared bounds of the challenge's action space."""

    def __init__(self, env):
        super().__init__(env)
        space = env.action_space()
        self.low = jnp.asarray(space.low)
        self.high = jnp.asarray(space.high)

    def step(self, key, state, action):
        action = jnp.clip(action, -1.0, 1.0)
        command = self.low + 0.5 * (action + 1.0) * (self.high - self.low)
        return self._env.step(key, state, command)

    def action_space(self):
        space = self._env.action_space()
        return Space(
            shape=space.shape,
            dtype=space.dtype,
            low=-jnp.ones(space.shape, space.dtype),
            high=jnp.ones(space.shape, space.dtype),
        )


class Centralized(Wrapper):
    """Gives each seat its own observation, the other seat's observation and the referee's state.

    The actor reads only the first OBSERVATION entries. Under renewal the block progress and the
    violated flags are zeroed.
    """

    def __init__(self, env, renewal: bool):
        super().__init__(env)
        self.renewal = renewal

    def _observe(self, timestep):
        referee = timestep.info["privileged"][..., 17:]
        if self.renewal:
            referee = referee.at[..., 1:].set(0.0)
        return jnp.concatenate([timestep.obs, timestep.obs[:, ::-1], referee], axis=-1)

    def observation_space(self):
        space = self._env.observation_space()
        *seats, size = space.shape
        shape = (*seats, 2 * size + 6)
        return Space(
            shape=shape,
            dtype=space.dtype,
            low=np.full(shape, -np.inf, np.float32),
            high=np.full(shape, np.inf, np.float32),
        )

    def init(self, key):
        state, timestep = self._env.init(key)
        return state, timestep.replace(obs=self._observe(timestep))

    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        return state, timestep.replace(obs=self._observe(timestep))


def _learner(AgentBase, podracer, state, record_shot):
    """An agent of the challenge's framework that acts with the trained actor."""
    actor = podracer.algorithm.network
    with jax.set_mesh(None):
        params = jax.device_put(jax.device_get(state.algorithm_state.params))
    (features,) = podracer.environment.observation_space().shape[-1:]
    space = podracer.environment.unwrapped.action_space()
    low = np.asarray(space.low[0], np.float32)
    high = np.asarray(space.high[0], np.float32)

    @jax.jit
    def act(params, observation):
        distribution = actor.apply(params, observation[None], temperature=0.0)
        return distribution.sample(seed=jax.random.key(0))[0]

    class Learner(AgentBase):
        def __init__(self, env_info, agent_id=1, **kwargs):
            super().__init__(env_info, agent_id, **kwargs)
            self.reset()

        def reset(self):
            self.previous_puck_x = None

        def draw_action(self, observation):
            observation = np.asarray(observation, np.float32)
            record_shot(self, observation)
            # the actor reads only the seat's own observation, which comes first
            padded = np.zeros(features, np.float32)
            padded[:OBSERVATION] = observation
            action = np.asarray(act(params, padded), np.float32)
            command = low + 0.5 * (action + 1.0) * (high - low)
            return command.reshape(2, FULL_JOINTS).astype(np.float64)

    return Learner


def play_pool(
    podracer,
    state,
    opponents: tuple = ("hold", "baseline", "ppo"),
    num_games: int = 16,
    steps_per_game: int = 3000,
    device: str = "cuda:0",
    log_dir: str = "pool",
    penalty_weight: float = 2.0,
) -> dict[str, float]:
    from air_hockey_challenge.framework.agent_base import AgentBase
    from air_hockey_challenge.framework.evaluate_tournament import run_tournament
    from baseline.baseline_agent.baseline_agent import BaselineAgent
    from examples.hold_agent import HoldAgent

    shot_speeds = []

    def record_shot(learner, observation):
        puck_x, puck_velocity = observation[0], observation[3:5]
        if (
            learner.previous_puck_x is not None
            and learner.previous_puck_x <= 1.51 < puck_x
            and puck_velocity[0] > 0.05
        ):
            shot_speeds.append(float(np.linalg.norm(puck_velocity)))
        learner.previous_puck_x = puck_x

    Learner = _learner(AgentBase, podracer, state, record_shot)
    builders = {
        "hold": lambda env_info, **kwargs: HoldAgent(env_info, **kwargs),
        "baseline": lambda env_info, **kwargs: BaselineAgent(env_info, **kwargs),
        "ppo": None,
    }
    results = {}
    score_differences, excess_penalties = [], []
    for opponent in opponents:
        shot_speeds.clear()
        with jax.set_mesh(None):
            report = run_tournament(
                lambda env_info, **kwargs: Learner(env_info, **kwargs),
                log_dir=f"{log_dir}/{opponent}",
                build_agent_2=builders[opponent],
                steps_per_game=steps_per_game,
                n_episodes=num_games,
                seed=0,
                device=device,
                save_away_data=True,
            )
        scores = np.asarray(report.scores, np.float64)
        faults = np.asarray(report.faults, np.float64)
        winners = np.asarray(report.winners)
        penalties = np.asarray(report.penalties, np.float64) / (steps_per_game / BLOCK)
        score_difference = float(np.mean(scores[:, 0] - scores[:, 1]))
        excess_penalty = float(np.mean(np.maximum(0.0, penalties[:, 0] - 1.5)))
        score_differences.append(score_difference)
        excess_penalties.append(excess_penalty)
        results |= {
            f"{opponent}/score_difference": score_difference,
            f"{opponent}/win_rate": float(np.mean(winners == 1)),
            f"{opponent}/draw_rate": float(np.mean(winners == 0)),
            f"{opponent}/loss_rate": float(np.mean(winners == 2)),
            f"{opponent}/score_for": float(scores[:, 0].mean()),
            f"{opponent}/score_against": float(scores[:, 1].mean()),
            f"{opponent}/faults_for": float(faults[:, 0].mean()),
            f"{opponent}/faults_against": float(faults[:, 1].mean()),
            f"{opponent}/penalty_per_block": float(penalties[:, 0].mean()),
            f"{opponent}/legal_rate": float(np.mean(penalties[:, 0] <= 1.5)),
            f"{opponent}/shots_per_game": len(shot_speeds) / num_games,
            f"{opponent}/shot_speed_mean": float(np.mean(shot_speeds))
            if shot_speeds
            else 0.0,
            f"{opponent}/shot_speed_max": float(np.max(shot_speeds))
            if shot_speeds
            else 0.0,
        }
    score_difference = float(np.mean(score_differences))
    excess_penalty = float(np.mean(excess_penalties))
    return {
        "objective": score_difference - penalty_weight * excess_penalty,
        "score_difference": score_difference,
        "excess_penalty": excess_penalty,
        **results,
    }


@dataclass(frozen=True)
class Pool(Artifact):
    """Plays the challenge's pool of agents once training reaches its last epoch."""

    name: str = "pool"
    num_steps: int = 0
    num_epochs: int = 1
    num_games: int = 16
    steps_per_game: int = 3000
    log_dir: str = "pool"

    def __call__(self, key, podracer, state, logs) -> Metrics:
        step = int(jax.device_get(state.step))
        if step < self.num_steps - self.num_steps // self.num_epochs:
            return Metrics(self.name, {})
        results = play_pool(
            podracer,
            state,
            num_games=self.num_games,
            steps_per_game=self.steps_per_game,
            log_dir=self.log_dir,
        )
        return Metrics(
            self.name, {f"{self.name}/{name}": value for name, value in results.items()}
        )
