from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import struct

from boonta.utils import Array, Key, Timestep

from .wrapper import Wrapper, WrapperState


@struct.dataclass
class MixtureState(WrapperState):
    variant: Array
    weights: Array


class Mixture(Wrapper):

    def __init__(self, env, inits: Sequence[Callable]):
        super().__init__(env)
        self.inits = tuple(inits)
        expected = jax.eval_shape(env.init, jax.random.key(0))
        for index, init in enumerate(self.inits):
            produced = jax.eval_shape(init, jax.random.key(0))
            if jax.tree.structure(produced) != jax.tree.structure(expected) or any(
                (leaf.shape, leaf.dtype) != (reference.shape, reference.dtype)
                for leaf, reference in zip(jax.tree.leaves(produced), jax.tree.leaves(expected))
            ):
                raise ValueError(
                    f"variant {index} starts from a different state or timestep than the "
                    "environment that steps the mixture, so it cannot share its dynamics"
                )

    def draw(self, key: Key, weights: Array) -> tuple[MixtureState, Timestep]:
        choice_key, init_key = jax.random.split(key)
        variant = jax.random.categorical(choice_key, jnp.log(weights))
        env_state, timestep = jax.lax.switch(variant, self.inits, init_key)
        return MixtureState(env_state, variant, weights), timestep

    def init(self, key: Key) -> tuple[MixtureState, Timestep]:
        num_variants = len(self.inits)
        return self.draw(key, jnp.full((num_variants,), 1.0 / num_variants))

    def reset(self, key: Key, state: MixtureState) -> tuple[MixtureState, Timestep]:
        return self.draw(key, state.weights)

    def step(
        self, key: Key, state: MixtureState, action: Array
    ) -> tuple[MixtureState, Timestep]:
        env_state, timestep = self._env.step(key, state.env_state, action)
        return state.replace(env_state=env_state), timestep

    def update(
        self, state: MixtureState, key: Key, weights: Array | None = None, **kwargs
    ) -> MixtureState:
        if kwargs:
            state = state.replace(env_state=self._env.update(state.env_state, key, **kwargs))
        if weights is not None:
            state = state.replace(weights=jnp.broadcast_to(weights, state.weights.shape))
        return state
