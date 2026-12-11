import math
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta.networks.perturbations import (
    Layer,
    Path,
    discover,
    estimate,
    perturb,
    sample,
    shift,
    vector_paths,
)
from boonta.utils import Array, Key, PyTree, Timestep, Transition, canonicalize_dtype


@struct.dataclass(frozen=True)
class EGGROLLConfig:
    population_size: int = 64
    rank: int = 1
    sigma: float = 0.05
    temperature: float = 0.0
    noise_reuse: int = 1
    group_size: int = 0
    freeze_nonlora: bool = False
    include: str | None = None
    exclude: str | None = None

    def __post_init__(self):
        if self.population_size < 2 or self.population_size % 2:
            raise ValueError("EGGROLL population_size must be even and at least two")
        if self.rank < 1 or not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("EGGROLL requires positive rank and finite positive sigma")
        if self.noise_reuse < 0:
            raise ValueError("EGGROLL noise_reuse must be non-negative")
        if self.group_size < 0 or (self.group_size and self.population_size % self.group_size):
            raise ValueError("EGGROLL group_size must be zero or divide population_size")


@struct.dataclass(frozen=True)
class EGGROLLState:
    step: Array
    generation: Array
    params: PyTree
    optimizer_state: optax.OptState
    noise_key: Key
    layers: tuple[Layer, ...] = struct.field(pytree_node=False, default=())
    vectors: tuple[Path, ...] = struct.field(pytree_node=False, default=())


@dataclass
class EGGROLL:
    cfg: EGGROLLConfig
    network: nn.Module
    optimizer: optax.GradientTransformation
    params: PyTree | None = None

    @property
    def pairs(self) -> int:
        return self.cfg.population_size // 2

    def init(self, key: Key, timestep: Timestep) -> tuple[EGGROLLState, None]:
        if timestep.reward.ndim != 1 or timestep.reward.shape[0] % self.cfg.population_size:
            raise ValueError(
                "EGGROLL requires single-agent rollouts with num_envs divisible by population_size"
            )
        params_key, noise_key = jax.random.split(key)
        params = self.params
        if params is None:
            params = self.network.init(params_key, timestep.obs, temperature=1.0)["params"]
        include, exclude = self.cfg.include, self.cfg.exclude
        layers = discover(
            self.network,
            {"params": params},
            timestep.obs,
            temperature=1.0,
            include=include,
            exclude=exclude,
        )
        vectors = () if self.cfg.freeze_nonlora else vector_paths(params, include, exclude)
        if not layers and not vectors:
            raise ValueError("EGGROLL found no parameter to perturb")
        state = EGGROLLState(
            step=jnp.array(0, dtype=canonicalize_dtype(jnp.int64)),
            generation=jnp.array(0, dtype=jnp.int32),
            params=params,
            optimizer_state=self.optimizer.init(params),
            noise_key=noise_key,
            layers=layers,
            vectors=vectors,
        )
        return state, None

    def directions(self, state: EGGROLLState):
        epoch = state.generation // self.cfg.noise_reuse if self.cfg.noise_reuse else 0
        return sample(
            state.noise_key,
            state.params,
            state.layers,
            state.vectors,
            self.pairs,
            self.cfg.rank,
            epoch,
        )

    def step(
        self,
        state: EGGROLLState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[EGGROLLState, PyTree, Array, dict]:
        def member(directions, sign, obs, key):
            sigma = sign * self.cfg.sigma * temperature
            with nn.intercept_methods(perturb(state.layers, directions, sigma)):
                dist = self.network.apply(
                    {"params": shift(state.params, directions, sigma)},
                    obs,
                    temperature=self.cfg.temperature * temperature,
                )
            return dist.sample(seed=key)

        obs = jax.tree.map(lambda x: x.reshape(self.pairs, 2, -1, *x.shape[1:]), timestep.obs)
        keys = jax.random.split(key, (self.pairs, 2))
        signs = jnp.array([1.0, -1.0])
        actions = jax.vmap(
            jax.vmap(member, in_axes=(None, 0, 0, 0)), in_axes=(0, None, 0, 0)
        )(self.directions(state), signs, obs, keys)
        return state, carry, actions.reshape(-1, *actions.shape[3:]), {}

    def update(
        self, state: EGGROLLState, key: Key, transitions: Transition
    ) -> EGGROLLState:
        rewards = transitions.second.reward.astype(jnp.float32)
        done = transitions.second.done
        alive = jnp.concatenate(
            (jnp.ones_like(done[:1]), jnp.cumprod(~done[:-1], axis=0).astype(bool)),
            axis=0,
        )
        returns = jnp.where(alive, rewards, 0).sum(axis=0)
        fitness = returns.reshape(self.cfg.population_size, -1).mean(axis=1)
        groups = fitness.reshape(-1, self.cfg.group_size or self.cfg.population_size)
        scores = (groups - groups.mean(axis=-1, keepdims=True)).ravel()
        scores = scores / jnp.sqrt(fitness.var() + 1e-5)
        weights = (
            -self.cfg.sigma * (scores[::2] - scores[1::2]) / math.sqrt(self.cfg.population_size)
        )
        gradients = estimate(state.params, self.directions(state), weights)
        updates, optimizer_state = self.optimizer.update(
            gradients, state.optimizer_state, state.params
        )
        lox.log(
            {"eggroll/fitness_mean": fitness.mean(), "eggroll/fitness_max": fitness.max()}
        )
        return state.replace(
            generation=state.generation + 1,
            params=optax.apply_updates(state.params, updates),
            optimizer_state=optimizer_state,
        )
