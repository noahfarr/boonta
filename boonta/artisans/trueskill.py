from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import trueskill
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes

from boonta.environments.wrappers import Vectorize
from boonta.utils import Array, Key, PyTree, load_checkpoint, resolve_checkpoint

from .artifact import Metrics

Bot = Callable[[PyTree, Key, Array], Array]
Player = Callable[[PyTree, PyTree], PyTree]


@dataclass(frozen=True)
class Saved:
    path: str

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
    opponents: Mapping[str, Bot | Saved] = field(default_factory=dict)
    player: Player | None = None
    num_games: int = 512
    name: str = "trueskill"
    ratings: dict[str, trueskill.Rating] = field(default_factory=dict, init=False)
    matches: dict = field(default_factory=dict, init=False)
    loaded: dict[str, PyTree] = field(default_factory=dict, init=False)

    def match(self, algorithm, environment, first: Bot | None, second: Bot | None):
        game = environment.unwrapped
        games = Vectorize(game, self.num_games)

        def act(bot, algorithm_state, carry, key, timestep, seat):
            if bot is not None:
                keys = jax.random.split(key, self.num_games)
                return carry, jax.vmap(bot)(timestep.obs, keys, seat)
            _, carry, action, _ = algorithm.step(
                algorithm_state, carry, key, timestep, temperature=0.0
            )
            return carry, jnp.take_along_axis(action, seat[:, None], axis=1)[:, 0]

        def play(first_state: PyTree, second_state: PyTree, key: Key) -> Array:
            seats = jnp.arange(self.num_games) % 2
            init_key, key = jax.random.split(key)
            environment_state, timestep = games.init(init_key)
            _, first_carry = algorithm.init(init_key, timestep)
            _, second_carry = algorithm.init(init_key, timestep)

            def turn(loop, _):
                environment_state, timestep, carries, returns, over, key = loop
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
                environment_state, timestep = games.step(step_key, environment_state, action)
                returns = returns + jnp.where(over[:, None], 0.0, timestep.reward)
                over = over | timestep.done.any(axis=-1)
                loop = (environment_state, timestep, (first_carry, second_carry), returns, over, key)
                return loop, None

            returns = jnp.zeros((self.num_games, 2), jnp.float32)
            over = jnp.zeros((self.num_games,), bool)
            loop = (environment_state, timestep, (first_carry, second_carry), returns, over, key)
            (_, _, _, returns, _, _), _ = jax.lax.scan(turn, loop, jnp.arange(game.time_limit()))
            mine = jnp.take_along_axis(returns, seats[:, None], axis=1)[:, 0]
            theirs = jnp.take_along_axis(returns, 1 - seats[:, None], axis=1)[:, 0]
            return jnp.where(mine > theirs, 1.0, jnp.where(mine < theirs, 0.0, 0.5))

        return jax.jit(auto_axes(play, out_sharding=P()))

    def subjects(self, state: PyTree) -> dict[str, PyTree]:
        def walk(node, path):
            if not isinstance(node, Mapping) or "params" in node:
                yield ":".join(path) or "learner", node
                return
            for key, child in node.items():
                yield from walk(child, path + [str(key)])

        algorithm_state = state.algorithm_state
        return dict(walk(getattr(algorithm_state, "roles", algorithm_state.params), []))

    def policies(self, state: PyTree) -> dict[str, PyTree]:
        algorithm_state = state.algorithm_state
        if self.player is None:
            return {"learner": algorithm_state}
        return {
            name: self.player(algorithm_state, subject)
            for name, subject in self.subjects(state).items()
        }

    @property
    def bots(self) -> dict[str, Bot]:
        return {
            name: opponent
            for name, opponent in self.opponents.items()
            if not isinstance(opponent, Saved)
        }

    def checkpointed(self, state: PyTree) -> dict[str, PyTree]:
        for name, opponent in self.opponents.items():
            if isinstance(opponent, Saved) and name not in self.loaded:
                path = resolve_checkpoint(opponent.path)
                self.loaded[name] = load_checkpoint(path, state).algorithm_state
        return self.loaded

    def score(self, podracer, first: str, second: str, players: dict, key: Key) -> np.ndarray:
        bots = tuple(name if name in self.bots else None for name in (first, second))
        if bots not in self.matches:
            self.matches[bots] = self.match(
                podracer.algorithm,
                podracer.environment,
                *(None if name is None else self.bots[name] for name in bots),
            )
        return np.asarray(self.matches[bots](players.get(first), players.get(second), key))

    def craft(self, key: Key, podracer: object, state: PyTree, logs: dict) -> Metrics:
        policies = self.policies(state)
        checkpoints = self.checkpointed(state)
        players = {**policies, **checkpoints}
        for name in (*players, *self.bots):
            self.ratings.setdefault(name, RATER.create_rating())

        bots = sorted(self.bots)
        pairs = [(a, b) for i, a in enumerate(bots) for b in bots[i + 1 :]]
        pairs += [(a, b) for a in sorted(checkpoints) for b in bots]
        pairs += [(a, b) for a in sorted(policies) for b in (*sorted(checkpoints), *bots)]

        data, results = {}, []
        for index, (first, second) in enumerate(pairs):
            scores = self.score(podracer, first, second, players, jax.random.fold_in(key, index))
            results.extend((first, second, float(score)) for score in scores)
            if first in policies:
                prefix = self.name if first == "learner" else f"{self.name}/{first}"
                data[f"{prefix}/score/{second}"] = float(scores.mean())

        rate(self.ratings, results)
        for name in policies:
            prefix = self.name if name == "learner" else f"{self.name}/{name}"
            data[f"{prefix}/rating"] = conservative(self.ratings[name])
            data[f"{prefix}/mu"] = self.ratings[name].mu
            data[f"{prefix}/sigma"] = self.ratings[name].sigma
        for name in self.opponents:
            data[f"{self.name}/{name}"] = conservative(self.ratings[name])
        return Metrics(self.name, data)
