from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from boonta.environments.wrappers import AutoReset, Vectorize, Wrapper
from boonta.utils import Array, Key, PyTree

from .artifact import Metrics

Bot = Callable[[Key, PyTree, Array], Array]


def win_rate(total: Array, steps: int) -> Array:
    return (total + 1.0) / 2.0


def reward_per_step(total: Array, steps: int) -> Array:
    return total / steps


def win_rate_per_round(total: Array, steps: int, rounds: int) -> Array:
    return (total / rounds + 1.0) / 2.0


class Gauntlet:

    def __init__(
        self,
        opponents: Mapping[str, Bot],
        num_games: int = 512,
        opening: int = 4,
        name: str = "gauntlet",
        scoring: Callable[[Array, int], Array] = win_rate,
    ):
        self.opponents = dict(opponents)
        self.num_games = num_games
        self.opening = opening
        self.name = name
        self.scoring = scoring
        self.matches = {}

    def match(self, algorithm, environment, opponent: Bot):
        game = environment
        while isinstance(game, Wrapper) and not isinstance(game, AutoReset):
            game = game._env
        if isinstance(game, AutoReset):
            game = game._env
        games = Vectorize(game, self.num_games)
        teams = jnp.asarray(getattr(game, "teams", tuple(range(game.num_agents))))
        agents = jnp.arange(game.num_agents)
        seats = jnp.arange(self.num_games) % (int(teams.max()) + 1)
        learner = teams == seats[:, None]

        def bots(keys: Key, environment_state: PyTree) -> Array:
            return jax.vmap(opponent, in_axes=(0, None, 0))(keys, environment_state, agents)

        def play(algorithm_state: PyTree, key: Key) -> tuple[Array, Array]:
            init_key, key = jax.random.split(key)
            environment_state, timestep = games.init(init_key)
            _, carry = algorithm.init(init_key, timestep)

            def turn(loop, ply):
                environment_state, timestep, carry, total, over, key = loop
                key, learner_key, bot_key, opening_key, step_key = jax.random.split(key, 5)
                _, carry, learned, _ = algorithm.step(
                    algorithm_state, carry, learner_key, timestep, temperature=0.0
                )
                bot_keys = jax.random.split(bot_key, (self.num_games, game.num_agents))
                rival = jax.vmap(bots)(bot_keys, environment_state)
                chosen = jnp.where(learner, learned, rival)
                opened = jax.random.categorical(
                    opening_key, jnp.where(games.action_mask(environment_state), 0.0, -jnp.inf)
                )
                action = jnp.where(ply < self.opening, opened, chosen)
                environment_state, timestep = games.step(step_key, environment_state, action)
                reward = jnp.sum(jnp.where(learner, timestep.reward, 0.0), axis=-1) / jnp.sum(
                    learner, axis=-1
                )
                total = total + jnp.where(over, 0.0, reward)
                over = over | timestep.terminated.all(axis=-1)
                return (environment_state, timestep, carry, total, over, key), None

            total = jnp.zeros((self.num_games,))
            over = jnp.zeros((self.num_games,), bool)
            (_, _, _, total, over, _), _ = jax.lax.scan(
                turn,
                (environment_state, timestep, carry, total, over, key),
                jnp.arange(game.time_limit()),
            )
            return self.scoring(total, game.time_limit()), over

        return jax.jit(play)

    def craft(self, key, algorithm, environment, state, logs) -> Metrics:
        data = {}
        for index, (name, opponent) in enumerate(self.opponents.items()):
            if name not in self.matches:
                self.matches[name] = self.match(algorithm, environment, opponent)
            score, _ = self.matches[name](
                state.algorithm_state, jax.random.fold_in(key, index)
            )
            data[f"{self.name}/{name}"] = float(np.mean(score))
        data[f"{self.name}/mean"] = float(np.mean(list(data.values())))
        return Metrics(self.name, data)
