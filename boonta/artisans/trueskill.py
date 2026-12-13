from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import trueskill
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes

from boonta.algorithms.wrappers.neural_population import NeuralPopulation
from boonta.algorithms.wrappers.population import Population
from boonta.utils import Array, Key, PyTree

from .artifact import Metrics

MU = 25.0
SIGMA = MU / 3.0
BETA = MU / 6.0
TAU = MU / 300.0

RATER = trueskill.TrueSkill(mu=MU, sigma=SIGMA, beta=BETA, tau=TAU, draw_probability=0.0)


def conservative(rating: trueskill.Rating) -> float:
    return rating.mu - 3.0 * rating.sigma


def rate(ratings: dict[str, trueskill.Rating], results: list[tuple[str, str, float]]) -> None:
    for a, b, score in results:
        if score > 0.5:
            ratings[a], ratings[b] = trueskill.rate_1vs1(ratings[a], ratings[b], env=RATER)
        elif score < 0.5:
            ratings[b], ratings[a] = trueskill.rate_1vs1(ratings[b], ratings[a], env=RATER)
        else:
            ratings[a], ratings[b] = trueskill.rate_1vs1(
                ratings[a], ratings[b], drawn=True, env=RATER
            )


@dataclass(frozen=True)
class Agent:
    algorithm: Any
    state: PyTree = None


def split_agents(name: str, agent: Agent) -> dict[str, Agent]:
    if isinstance(agent.algorithm, Population):
        return {
            f"{name}/member:{index}": Agent(
                agent.algorithm.algorithm,
                jax.tree.map(lambda leaf: leaf[index], agent.state.algorithm_states),
            )
            for index in range(agent.algorithm.count)
        }
    if isinstance(agent.algorithm, NeuralPopulation):
        single = replace(agent.algorithm, groups=1)
        return {
            f"{name}/policy:{index}": Agent(
                single,
                agent.state.replace(
                    members=jnp.full((1,), index, jnp.int32),
                    opponents=jnp.zeros((1,), jnp.int32),
                ),
            )
            for index in range(1, agent.algorithm.size)
        }
    return {name: agent}


@dataclass
class TrueSkill:
    opponents: Mapping[str, Agent] = field(default_factory=dict)
    name: str = "trueskill"
    tolerance: float = 1e-5
    ratings: dict[str, trueskill.Rating] = field(default_factory=dict, init=False)
    matches: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.opponents = {
            name: opponent if isinstance(opponent, Agent) else Agent(opponent)
            for name, opponent in self.opponents.items()
        }

    def match(self, environment, first: Agent, second: Agent):
        if environment.num_agents != 2:
            raise ValueError(
                f"TrueSkill plays both seats itself, so it needs an environment with two agents, "
                f"not {environment.num_agents}"
            )
        num_games = environment.num_envs

        def act(player, state, carry, key, timestep, seats):
            _, carry, action, _ = player.algorithm.step(
                state, carry, key, timestep.seat(seats), temperature=0.0
            )
            return carry, action

        def play(first_state: PyTree, second_state: PyTree, key: Key) -> tuple[Array, Array]:
            seats = jnp.arange(num_games) % 2
            init_key, key = jax.random.split(key)
            environment_state, timestep = environment.init(init_key)
            carries = tuple(
                player.algorithm.init(init_key, timestep.seat(side))[1]
                for player, side in ((first, seats), (second, 1 - seats))
            )

            def turn(loop, _):
                environment_state, timestep, carries, returns, over, imbalance, key = loop
                key, first_key, second_key, step_key = jax.random.split(key, 4)
                first_carry, first_action = act(
                    first, first_state, carries[0], first_key, timestep, seats
                )
                second_carry, second_action = act(
                    second, second_state, carries[1], second_key, timestep, 1 - seats
                )
                action = jnp.where(
                    jnp.arange(2) == seats[:, None], first_action[:, None], second_action[:, None]
                )
                environment_state, timestep = environment.step(step_key, environment_state, action)
                reward = jnp.where(over[:, None], 0.0, timestep.reward)
                imbalance = jnp.maximum(
                    imbalance,
                    jnp.max(
                        jnp.abs(reward.sum(axis=-1))
                        - self.tolerance * (jnp.abs(reward).sum(axis=-1) + 1.0)
                    ),
                )
                over = over | timestep.done.any(axis=-1)
                carries = (first_carry, second_carry)
                loop = (environment_state, timestep, carries, returns + reward, over, imbalance, key)
                return loop, None

            loop = (
                environment_state,
                timestep,
                carries,
                jnp.zeros((num_games, 2), jnp.float32),
                jnp.zeros((num_games,), bool),
                jnp.float32(-jnp.inf),
                key,
            )
            (environment_state, _, _, returns, _, imbalance, _), _ = jax.lax.scan(
                turn, loop, jnp.arange(environment.time_limit())
            )
            environment.close(environment_state)
            mine = jnp.take_along_axis(returns, seats[:, None], axis=1)[:, 0]
            return jnp.where(mine > 0.0, 1.0, jnp.where(mine < 0.0, 0.0, 0.5)), imbalance

        return jax.jit(auto_axes(play, out_sharding=P()))

    def score(self, environment, players: dict, first: str, second: str, key: Key) -> np.ndarray:
        if (first, second) not in self.matches:
            self.matches[first, second] = self.match(environment, players[first], players[second])

        scores, imbalance = self.matches[first, second](
            players[first].state, players[second].state, key
        )
        if float(imbalance) > 0.0:
            raise ValueError(
                "TrueSkill scores each game by the sign of a seat's return, so the game's "
                "rewards must be zero-sum, but the two seats' rewards did not cancel"
            )
        return np.asarray(scores)

    def craft(self, key: Key, podracer: object, state: PyTree, logs: dict) -> Metrics:
        learners = split_agents("learner", Agent(podracer.algorithm, state.algorithm_state))
        players = {**learners}
        for name, opponent in self.opponents.items():
            players.update(split_agents(name, opponent))
        for name in players:
            self.ratings.setdefault(name, RATER.create_rating())

        environment = getattr(podracer.environment, "game", podracer.environment)
        names = sorted(players)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]

        data, results = {}, []
        for index, (first, second) in enumerate(pairs):
            scores = self.score(environment, players, first, second, jax.random.fold_in(key, index))
            results.extend((first, second, float(score)) for score in scores)
            for learner, rival, score in ((first, second, scores.mean()), (second, first, 1.0 - scores.mean())):
                if learner in learners and rival not in learners:
                    prefix = "" if len(learners) == 1 else f"{learner}/"
                    data[f"{self.name}/score/{prefix}{rival}"] = float(score)

        rate(self.ratings, results)
        best = max(learners, key=lambda name: conservative(self.ratings[name]))
        data[f"{self.name}/rating"] = conservative(self.ratings[best])
        data[f"{self.name}/mu"] = self.ratings[best].mu
        data[f"{self.name}/sigma"] = self.ratings[best].sigma
        for name in players:
            if name != "learner":
                data[f"{self.name}/{name}"] = conservative(self.ratings[name])
        return Metrics(self.name, data)
