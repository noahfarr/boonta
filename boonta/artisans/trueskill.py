from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import trueskill
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes

from boonta.utils import Array, Key, PyTree, load_checkpoint, resolve_checkpoint

from .artifact import Metrics

Bot = Callable[[PyTree, Key, Array], Array]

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


@dataclass
class TrueSkill:
    opponents: Mapping[str, Bot | str] = field(default_factory=dict)
    name: str = "trueskill"
    tolerance: float = 1e-5
    ratings: dict[str, trueskill.Rating] = field(default_factory=dict, init=False)
    matches: dict = field(default_factory=dict, init=False)
    checkpoints: dict[str, PyTree] = field(default_factory=dict, init=False)

    @property
    def bots(self) -> dict[str, Bot]:
        return {name: bot for name, bot in self.opponents.items() if not isinstance(bot, str)}

    def match(self, podracer, first: Bot | None, second: Bot | None):
        algorithm, environment = podracer.algorithm, podracer.environment
        if environment.num_agents != 2:
            raise ValueError(
                f"TrueSkill plays both seats itself, so it needs an environment with two agents, "
                f"not {environment.num_agents}"
            )
        num_games = environment.num_envs

        def act(bot, algorithm_state, carry, key, timestep, seat):
            if bot is not None:
                return carry, jax.vmap(bot)(timestep.obs, jax.random.split(key, num_games), seat)
            _, carry, action, _ = algorithm.step(
                algorithm_state, carry, key, timestep, temperature=0.0
            )
            return carry, jnp.take_along_axis(action, seat[:, None], axis=1)[:, 0]

        def play(first_state: PyTree, second_state: PyTree, key: Key) -> tuple[Array, Array]:
            seats = jnp.arange(num_games) % 2
            init_key, key = jax.random.split(key)
            environment_state, timestep = environment.init(init_key)
            carries = tuple(
                None if bot is not None else algorithm.init(init_key, timestep)[1]
                for bot in (first, second)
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
                    jnp.max(jnp.abs(reward.sum(axis=-1)) - self.tolerance * (jnp.abs(reward).sum(axis=-1) + 1.0)),
                )
                over = over | timestep.done.any(axis=-1)
                loop = (environment_state, timestep, (first_carry, second_carry), returns + reward, over, imbalance, key)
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

    def load(self, state: PyTree) -> dict[str, PyTree]:
        for name, path in self.opponents.items():
            if isinstance(path, str) and name not in self.checkpoints:
                self.checkpoints[name] = load_checkpoint(resolve_checkpoint(path), state).algorithm_state
        return self.checkpoints

    def score(self, podracer, first: str, second: str, players: dict, key: Key) -> np.ndarray:
        bots = tuple(name if name in self.bots else None for name in (first, second))
        if bots not in self.matches:
            self.matches[bots] = self.match(
                podracer, *(None if name is None else self.bots[name] for name in bots)
            )
        scores, imbalance = self.matches[bots](players.get(first), players.get(second), key)
        if float(imbalance) > 0.0:
            raise ValueError(
                "TrueSkill scores each game by the sign of a seat's return, so the game's "
                "rewards must be zero-sum, but the two seats' rewards did not cancel"
            )
        return np.asarray(scores)

    def craft(self, key: Key, podracer: object, state: PyTree, logs: dict) -> Metrics:
        players = {"learner": state.algorithm_state, **self.load(state)}
        for name in (*players, *self.bots):
            self.ratings.setdefault(name, RATER.create_rating())

        bots = sorted(self.bots)
        saved = sorted(set(self.opponents) - set(bots))
        pairs = [(a, b) for i, a in enumerate(bots) for b in bots[i + 1 :]]
        pairs += [(a, b) for a in saved for b in bots]
        pairs += [("learner", b) for b in (*saved, *bots)]

        data, results = {}, []
        for index, (first, second) in enumerate(pairs):
            scores = self.score(podracer, first, second, players, jax.random.fold_in(key, index))
            results.extend((first, second, float(score)) for score in scores)
            if first == "learner":
                data[f"{self.name}/score/{second}"] = float(scores.mean())

        rate(self.ratings, results)
        learner = self.ratings["learner"]
        data[f"{self.name}/rating"] = conservative(learner)
        data[f"{self.name}/mu"] = learner.mu
        data[f"{self.name}/sigma"] = learner.sigma
        for name in self.opponents:
            data[f"{self.name}/{name}"] = conservative(self.ratings[name])
        return Metrics(self.name, data)
