from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import trueskill
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes

from boonta.algorithms.wrappers import Wrapper as AlgorithmWrapper
from boonta.environments.wrappers import Opponent, Wrapper as EnvironmentWrapper
from boonta.utils import Array, Key, PyTree, join_seats, take_seat

from .artifact import Metrics

MU = 25.0
SIGMA = MU / 3.0
BETA = MU / 6.0
TAU = MU / 300.0

RATER = trueskill.TrueSkill(
    mu=MU, sigma=SIGMA, beta=BETA, tau=TAU, draw_probability=0.0
)


def conservative(rating: trueskill.Rating) -> float:
    return rating.mu - 3.0 * rating.sigma


def rate(
    ratings: dict[str, trueskill.Rating], results: list[tuple[str, str, float]]
) -> None:
    for a, b, score in results:
        if score > 0.5:
            ratings[a], ratings[b] = trueskill.rate_1vs1(
                ratings[a], ratings[b], env=RATER
            )
        elif score < 0.5:
            ratings[b], ratings[a] = trueskill.rate_1vs1(
                ratings[b], ratings[a], env=RATER
            )
        else:
            ratings[a], ratings[b] = trueskill.rate_1vs1(
                ratings[a], ratings[b], drawn=True, env=RATER
            )


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class Agent:
    algorithm: Any
    state: PyTree = None

    def tree_flatten_with_keys(self):
        algorithm, state = self.algorithm, self.state
        while isinstance(algorithm, AlgorithmWrapper) and not hasattr(
            algorithm, "split"
        ):
            algorithm, state = algorithm.algorithm, state.algorithm_state
        if hasattr(algorithm, "split"):
            children = [
                (jax.tree_util.DictKey(name), Agent(child_alg, child_state))
                for name, (child_alg, child_state) in algorithm.split(state).items()
            ]
            return children, tuple(k.key for k, _ in children)
        return [(jax.tree_util.DictKey(""), Agent(algorithm, state))], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        if aux is None:
            return children[0]
        return dict(zip(aux, children, strict=True))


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

        def step(player, state, carry, key, timestep, seats):
            _, carry, action, _ = player.algorithm.step(
                state, carry, key, timestep.seat(seats), temperature=0.0
            )
            return carry, action

        def play(
            first_state: PyTree, second_state: PyTree, key: Key
        ) -> tuple[Array, Array]:
            seats = jnp.arange(num_games) % 2
            init_key, key = jax.random.split(key)
            environment_state, timestep = environment.init(init_key)
            carries = tuple(
                player.algorithm.init(init_key, timestep.seat(side))[1]
                for player, side in ((first, seats), (second, 1 - seats))
            )

            def turn(game_state, _):
                environment_state, timestep, carries, returns, dones, imbalance, key = (
                    game_state
                )
                key, first_key, second_key, step_key = jax.random.split(key, 4)
                first_carry, second_carry = carries
                first_carry, first_action = step(
                    first, first_state, first_carry, first_key, timestep, seats
                )
                second_carry, second_action = step(
                    second, second_state, second_carry, second_key, timestep, 1 - seats
                )
                action = join_seats(first_action, second_action, seats)
                environment_state, timestep = environment.step(
                    step_key, environment_state, action
                )
                reward = jnp.where(dones[:, None], 0.0, timestep.reward)
                imbalance = jnp.maximum(
                    imbalance,
                    jnp.max(
                        jnp.abs(reward.sum(axis=-1))
                        - self.tolerance * (jnp.abs(reward).sum(axis=-1) + 1.0)
                    ),
                )
                dones = dones | timestep.done.any(axis=-1)
                carries = (first_carry, second_carry)
                game_state = (
                    environment_state,
                    timestep,
                    carries,
                    returns + reward,
                    dones,
                    imbalance,
                    key,
                )
                return game_state, None

            game_state = (
                environment_state,
                timestep,
                carries,
                jnp.zeros((num_games, 2), jnp.float32),
                jnp.zeros((num_games,), bool),
                jnp.float32(-jnp.inf),
                key,
            )
            (environment_state, _, _, returns, _, imbalance, _), _ = jax.lax.scan(
                turn, game_state, jnp.arange(environment.time_limit())
            )
            environment.close(environment_state)
            seat_0_return = take_seat(returns, seats)
            return (
                jnp.where(
                    seat_0_return > 0.0, 1.0, jnp.where(seat_0_return < 0.0, 0.0, 0.5)
                ),
                imbalance,
            )

        return jax.jit(auto_axes(play, out_sharding=P()))

    def score(
        self, environment, players: dict, first: str, second: str, key: Key
    ) -> np.ndarray:
        if (first, second) not in self.matches:
            self.matches[first, second] = self.match(
                environment, players[first], players[second]
            )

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
        leaves, _ = jax.tree_util.tree_flatten_with_path(
            {
                "learner": Agent(podracer.algorithm, state.algorithm_state),
                **self.opponents,
            },
            is_leaf=lambda x: isinstance(x, Agent)
            and not isinstance(x.algorithm, AlgorithmWrapper),
        )
        players = {
            "/".join(k.key for k in path if k.key): agent for path, agent in leaves
        }
        learners = {
            name
            for name in players
            if name == "learner" or name.startswith("learner/")
        }
        for name in players:
            self.ratings.setdefault(name, RATER.create_rating())

        opponent = (
            podracer.environment.find(Opponent)
            if isinstance(podracer.environment, EnvironmentWrapper)
            else None
        )
        environment = opponent._env if opponent is not None else podracer.environment
        names = sorted(players)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]

        data, results = {}, []
        for index, (first, second) in enumerate(pairs):
            scores = self.score(
                environment, players, first, second, jax.random.fold_in(key, index)
            )
            results.extend((first, second, float(score)) for score in scores)
            for learner, rival, score in (
                (first, second, scores.mean()),
                (second, first, 1.0 - scores.mean()),
            ):
                if learner in learners and rival not in learners:
                    prefix = "" if len(learners) == 1 else f"{learner}/"
                    data[f"{self.name}/score/{prefix}{rival}"] = float(score)

        rate(self.ratings, results)
        rating = max((self.ratings[name] for name in learners), key=conservative)
        data[f"{self.name}/rating"] = conservative(rating)
        data[f"{self.name}/mu"] = rating.mu
        data[f"{self.name}/sigma"] = rating.sigma
        for name in players:
            if name != "learner":
                data[f"{self.name}/{name}"] = conservative(self.ratings[name])
        return Metrics(self.name, data)
