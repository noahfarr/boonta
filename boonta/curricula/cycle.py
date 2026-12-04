import jax
import lox

from boonta.algorithms import Algorithm
from boonta.podracers.podracer import Pit
from boonta.utils import Key, PyTree
from boonta.utils.typing import Environment


class Cycle(Pit):

    def __init__(self, environment: Environment, steps_per_variant: int):
        self.environment = environment
        lap_size = environment.num_envs * environment.num_agents
        self.laps_per_variant = max(int(steps_per_variant) // lap_size, 1)
        self.num_variants = len(environment.inits)
        state, _ = jax.eval_shape(environment.init, jax.random.key(0))
        self.owned = type(state)

    def __call__(self, key: Key, state: PyTree) -> PyTree:
        variant = (state.algorithm_state.step // self.laps_per_variant) % self.num_variants
        lox.log({"curriculum/variant": variant})
        weights = jax.nn.one_hot(variant, self.num_variants)

        def assign(node):
            if isinstance(node, self.owned):
                return self.environment.update(node, key, weights=weights)
            return node

        environment_state = jax.tree.map(
            assign, state.environment_state, is_leaf=lambda node: isinstance(node, self.owned)
        )
        return state.replace(environment_state=environment_state)


def make(
    algorithm: Algorithm, environment: Environment, steps_per_variant: int, **kwargs
) -> tuple[Algorithm, Environment, Pit, None]:
    return algorithm, environment, Cycle(environment, steps_per_variant), None
