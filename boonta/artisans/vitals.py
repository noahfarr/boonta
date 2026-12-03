from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from boonta.utils import Array, Key, PyTree

from .artifact import Metrics


def dormant_fraction(activations: Array, threshold: float) -> Array:
    scores = jnp.abs(activations).mean(axis=0)
    scores = scores / jnp.maximum(scores.mean(), 1e-8)
    return (scores <= threshold).mean()


def singular_values(activations: Array) -> Array:
    eigenvalues = jnp.linalg.eigvalsh(activations.T @ activations)
    return jnp.sqrt(jnp.clip(eigenvalues, 0.0))[::-1]


def effective_rank(values: Array) -> Array:
    weights = values / jnp.maximum(values.sum(), 1e-8)
    return jnp.exp(-jnp.sum(jnp.where(weights > 0, weights * jnp.log(weights), 0.0)))


def srank(values: Array, delta: float) -> Array:
    cumulative = jnp.cumsum(values) / jnp.maximum(values.sum(), 1e-8)
    return jnp.searchsorted(cumulative, 1.0 - delta) + 1


def _name(path) -> str:
    *layer, _ = (str(getattr(part, "key", getattr(part, "idx", part))) for part in path)
    return "/".join(layer)


def _record(call, args, kwargs, context):
    module = context.module
    if context.method_name == "__call__" and "kernel" in module.variables.get("params", {}):
        module.sow("vitals", "inputs", args[0], reduce_fn=lambda _, value: value)
    return call(*args, **kwargs)


class Vitals:

    def __init__(
        self,
        num_envs: int = 64,
        num_steps: int = 32,
        threshold: float = 0.01,
        delta: float = 0.01,
        temperature: float = 1.0,
        name: str = "vitals",
    ):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.threshold = threshold
        self.delta = delta
        self.temperature = temperature
        self.name = name
        self.batch = None
        self.measured = None

    def collect(self, algorithm, environment, algorithm_state: PyTree, key: Key):
        init_key, key = jax.random.split(key)
        environment_state, timestep = environment.init(init_key)
        _, carry = algorithm.init(init_key, timestep)
        if carry is None:
            raise ValueError("Vitals replays recurrent networks, and this algorithm has no carry")
        start = jax.tree.map(lambda leaf: leaf[: self.num_envs], carry)

        def advance(loop, _):
            environment_state, timestep, carry, key = loop
            key, algorithm_key, environment_key = jax.random.split(key, 3)
            _, carry, action, _ = algorithm.step(
                algorithm_state, carry, algorithm_key, timestep, temperature=self.temperature
            )
            environment_state, following = environment.step(environment_key, environment_state, action)
            return (environment_state, following, carry, key), timestep

        _, timesteps = jax.lax.scan(
            advance, (environment_state, timestep, carry, key), length=self.num_steps
        )
        timesteps = jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1)[: self.num_envs], timesteps)
        return timesteps, start

    def measure(self, algorithm, algorithm_state: PyTree, timesteps, carry: PyTree) -> dict:
        with nn.intercept_methods(_record):
            _, variables = algorithm.network.apply(
                algorithm_state.params,
                timesteps.obs,
                timesteps.action,
                timesteps.reward,
                timesteps.done,
                carry=carry,
                temperature=1.0,
                mutable=["vitals"],
            )
        data = {f"{self.name}/weight_norm": optax.global_norm(algorithm_state.params["params"])}
        sown, _ = jax.tree_util.tree_flatten_with_path(variables.get("vitals", {}))
        for path, activations in sown:
            *_, width = activations.shape
            activations = activations.reshape(-1, width).astype(jnp.float32)
            values = singular_values(activations)
            prefix = f"{self.name}/{_name(path)}"
            data[f"{prefix}/dormant_fraction"] = dormant_fraction(activations, self.threshold)
            data[f"{prefix}/effective_rank"] = effective_rank(values)
            data[f"{prefix}/srank"] = srank(values, self.delta)
        return data

    def craft(self, key, algorithm, environment, state, logs) -> Metrics:
        if self.batch is None:
            collect = jax.jit(partial(self.collect, algorithm, environment))
            self.batch = collect(state.algorithm_state, key)
            self.measured = jax.jit(partial(self.measure, algorithm))
        data = jax.device_get(self.measured(state.algorithm_state, *self.batch))
        return Metrics(self.name, {name: float(value) for name, value in data.items()})
