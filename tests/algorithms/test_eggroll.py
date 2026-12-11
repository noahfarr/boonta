import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import numpy as np
import optax
import pytest

from boonta.algorithms.eggroll import EGGROLL, EGGROLLConfig
from boonta.networks import Categorical, SquashedGaussian
from boonta.networks.perturbations import (
    discover,
    estimate,
    perturb,
    sample,
    shift,
    vector_paths,
)
from boonta.utils import Timestep, Transition
from hangar.recipes.eggroll_gymnax import mlp


class Attention(nn.Module):
    """A query projection to (heads, head_dim), a norm, and an output projection back."""

    @nn.compact
    def __call__(self, x):
        heads = nn.DenseGeneral((2, 3), name="query")(x)
        heads = nn.LayerNorm(name="norm")(heads)
        return nn.DenseGeneral(4, axis=(-2, -1), name="out")(jnp.tanh(heads))


class Guided(nn.Module):
    """Doubles its batch internally, as classifier-free guidance does."""

    @nn.compact
    def __call__(self, x):
        both = nn.Dense(2)(jnp.concatenate([x, 2 * x]))
        conditional, unconditional = jnp.split(both, 2)
        return unconditional + 1.5 * (conditional - unconditional)


class Scanned(nn.Module):
    @nn.compact
    def __call__(self, x):
        layer = nn.scan(
            lambda module, carry, _: (module(carry), None),
            variable_axes={"params": 0},
            split_rngs={"params": True},
            length=2,
        )
        x, _ = layer(nn.Dense(3), x, None)
        return x


def _setup(network, x, pairs, rank, key=2, epoch=0):
    params = network.init(jax.random.key(1), x)["params"]
    layers = discover(network, {"params": params}, x)
    vectors = vector_paths(params)
    directions = sample(jax.random.key(key), params, layers, vectors, pairs, rank, epoch)
    return params, layers, directions


def _members(network, params, layers, directions, sigma, x):
    """Every member's output: x of shape (pairs, 2, batch, ...)."""

    def member(directions, sign, x):
        with nn.intercept_methods(perturb(layers, directions, sign * sigma)):
            return network.apply({"params": shift(params, directions, sign * sigma)}, x)

    return jax.vmap(jax.vmap(member, in_axes=(None, 0, 0)), in_axes=(0, None, 0))(
        directions, jnp.array([1.0, -1.0]), x
    )


def _official(params, noise_key, in_ndims, pairs, rank, sigma, epoch=0):
    """Each member's parameters as the official EGGROLL defines them.

    Written from the official formulas, not from boonta: one key per leaf in
    tree order, folded with the epoch and the pair; a kernel of shape (in, out)
    moves by sign * sigma / sqrt(rank) * A @ B.T, where a standard normal draw
    of shape (out + in, rank) holds B in its first `out` rows and A in the rest;
    a leaf with at most one axis moves by sign * sigma times a standard normal
    of its shape; any other leaf stays.
    """
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    keys = jax.random.split(noise_key, len(leaves))
    members = []
    for member in range(2 * pairs):
        pair, sign = member // 2, 1.0 if member % 2 == 0 else -1.0
        moved = []
        for (path, leaf), key in zip(leaves, keys):
            names = tuple(entry.key for entry in path)
            key = jax.random.fold_in(jax.random.fold_in(key, epoch), pair)
            if names[-1] == "kernel":
                n_in_axes = in_ndims[names[:-1]]
                n_in = math.prod(leaf.shape[:n_in_axes])
                n_out = math.prod(leaf.shape[n_in_axes:])
                draw = jax.random.normal(key, (n_out + n_in, rank), leaf.dtype)
                b, a = draw[:n_out], draw[n_out:]
                noise = (sigma / math.sqrt(rank)) * a @ b.T
                moved.append(leaf + sign * noise.reshape(leaf.shape))
            elif leaf.ndim <= 1:
                moved.append(leaf + sign * sigma * jax.random.normal(key, leaf.shape, leaf.dtype))
            else:
                moved.append(leaf)
        members.append(jax.tree.unflatten(jax.tree.structure(params), moved))
    return members


@pytest.mark.parametrize(
    "network, features",
    [(mlp((5, 2)), 3), (Attention(), 4), (Guided(), 3)],
    ids=["dense", "dense_general", "guided"],
)
def test_each_member_plays_the_official_perturbed_weights(network, features):
    pairs, rank, sigma, epoch = 2, 2, 0.3, 3
    x = jax.random.normal(jax.random.key(0), (pairs, 2, 5, features))
    params, layers, directions = _setup(network, x[0, 0], pairs, rank, epoch=epoch)
    in_ndims = {layer.path: layer.in_ndim for layer in layers}

    outputs = jax.jit(lambda *args: _members(network, params, layers, *args))(
        directions, sigma, x
    )

    official = _official(params, jax.random.key(2), in_ndims, pairs, rank, sigma, epoch)
    for member, member_params in enumerate(official):
        pair, side = divmod(member, 2)
        expected = network.apply({"params": member_params}, x[pair, side])
        np.testing.assert_allclose(outputs[pair, side], expected, atol=1e-5)


@pytest.mark.parametrize("group_size", [0, 2])
def test_update_matches_the_official_eggroll_update(group_size):
    cfg = EGGROLLConfig(population_size=4, rank=2, sigma=0.2, group_size=group_size)
    algorithm = EGGROLL(cfg, Categorical(mlp((3, 2))), optax.sgd(0.5))
    obs = jnp.arange(24, dtype=jnp.float32).reshape(8, 3) / 24
    state, _ = algorithm.init(jax.random.key(0), Timestep(obs=obs, reward=jnp.zeros(8)))

    raw = jnp.array([4.0, 2.0, 1.0, 3.0])
    done = jnp.array([[True] * 8, [False] * 8])
    second = Timestep(
        obs=None,
        reward=jnp.stack((jnp.repeat(raw, 2), jnp.arange(8) * 100.0)),
        terminated=done,
        truncated=jnp.zeros_like(done),
    )
    updated, _ = jax.jit(lox.spool(algorithm.update))(
        state, jax.random.key(1), Transition(second=second)
    )

    # official: scores centred over the population or within groups, divided by
    # the population's sqrt(var + 1e-5); gradient -sqrt(N) * mean_i(z_i * noise_i)
    groups = raw.reshape(-1, group_size or 4)
    z = (groups - groups.mean(-1, keepdims=True)).ravel() / jnp.sqrt(raw.var() + 1e-5)
    in_ndims = {layer.path: layer.in_ndim for layer in state.layers}
    members = _official(state.params, state.noise_key, in_ndims, 2, cfg.rank, cfg.sigma)
    noises = [jax.tree.map(jnp.subtract, m, state.params) for m in members]
    gradient = jax.tree.map(
        lambda *n: -math.sqrt(4) * jnp.tensordot(z, jnp.stack(n), axes=1) / 4, *noises
    )
    expected = jax.tree.map(lambda p, g: p - 0.5 * g, state.params, gradient)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6), updated.params, expected
    )
    assert updated.generation == 1


@pytest.mark.parametrize("noise_reuse, same", [(0, True), (2, True), (1, False)])
def test_noise_reuse_holds_directions_for_that_many_generations(noise_reuse, same):
    algorithm = EGGROLL(
        EGGROLLConfig(population_size=2, noise_reuse=noise_reuse),
        Categorical(mlp((2,))),
        optax.sgd(1.0),
    )
    timestep = Timestep(obs=jnp.ones((2, 3)), reward=jnp.zeros(2))
    state, _ = algorithm.init(jax.random.key(0), timestep)
    first = algorithm.directions(state)
    second = algorithm.directions(state.replace(generation=state.generation + 1))
    assert np.allclose(first.outputs[("layers_1",)], second.outputs[("layers_1",)]) == same


def test_discover_finds_every_dense_layer_and_filters_by_path():
    network = nn.Sequential([mlp((4, 4)), Attention()])
    x = jnp.ones((2, 3))
    variables = network.init(jax.random.key(0), x)

    paths = ["/".join(layer.path) for layer in discover(network, variables, x)]
    assert paths == [
        "layers_0/layers_1",
        "layers_0/layers_3",
        "layers_1/out",
        "layers_1/query",
    ]
    included = discover(network, variables, x, include="query|out", exclude="out")
    assert ["/".join(layer.path) for layer in included] == ["layers_1/query"]
    in_ndims = [layer.in_ndim for layer in discover(network, variables, x, include="^layers_1/")]
    assert in_ndims == [2, 1]
    assert vector_paths(variables["params"], include="norm") == (
        ("layers_1", "norm", "bias"),
        ("layers_1", "norm", "scale"),
    )


def test_discover_refuses_kernels_stacked_by_a_lifted_transform():
    network = Scanned()
    x = jnp.ones((2, 3))
    variables = network.init(jax.random.key(0), x)
    with pytest.raises(ValueError, match="stacked"):
        discover(network, variables, x)


def test_estimate_is_shaped_like_params_with_zeros_outside_the_perturbed_leaves():
    network = mlp((4, 2))
    x = jnp.ones((2, 3))
    params = network.init(jax.random.key(0), x)["params"]
    layers = discover(network, {"params": params}, x, exclude="layers_3")
    vectors = vector_paths(params, exclude="layers_3")
    directions = sample(jax.random.key(1), params, layers, vectors, 3, 1)

    gradients = estimate(params, directions, jnp.ones(3))

    assert jax.tree.structure(gradients) == jax.tree.structure(params)
    assert not np.any(gradients["layers_3"]["kernel"])
    assert not np.any(gradients["layers_3"]["bias"])
    assert np.any(gradients["layers_1"]["kernel"])
    assert np.any(gradients["layers_1"]["bias"])


def test_mirrored_estimate_is_unbiased_for_a_linear_objective():
    network = nn.Dense(2)
    pairs, sigma = 200_000, 0.1
    x = jnp.array([[1.0, -2.0, 0.5]])
    readout = jnp.array([0.7, -1.3])
    params, layers, directions = _setup(network, x, pairs, 1)

    batch = jnp.broadcast_to(x, (pairs, 2, *x.shape))
    fitness = (_members(network, params, layers, directions, sigma, batch) @ readout).sum(-1)
    weights = (fitness[:, 0] - fitness[:, 1]) / (2 * sigma * pairs)
    gradient = estimate(params, directions, weights)

    np.testing.assert_allclose(gradient["kernel"], x.T * readout, atol=0.05)
    np.testing.assert_allclose(gradient["bias"], readout, atol=0.05)


@pytest.mark.parametrize("head", [Categorical, SquashedGaussian], ids=["discrete", "continuous"])
def test_at_temperature_zero_eggroll_plays_the_unperturbed_greedy_policy(head):
    network = mlp((5, 4))
    algorithm = EGGROLL(
        EGGROLLConfig(population_size=4, temperature=1.0), head(network), optax.sgd(1.0)
    )
    obs = jax.random.normal(jax.random.key(1), (8, 3))
    timestep = Timestep(obs=obs, reward=jnp.zeros(8))
    state, carry = algorithm.init(jax.random.key(0), timestep)
    step = jax.jit(algorithm.step)

    _, _, greedy, _ = step(state, carry, jax.random.key(2), timestep, 0.0)
    outputs = network.apply({"params": state.params}, obs)
    expected = outputs.argmax(-1) if head is Categorical else jnp.tanh(outputs[..., :2])
    np.testing.assert_allclose(greedy, expected, atol=1e-6)

    _, _, explored, _ = step(state, carry, jax.random.key(2), timestep, 1.0)
    assert not np.allclose(explored, greedy)


def test_freeze_nonlora_perturbs_only_kernels():
    algorithm = EGGROLL(
        EGGROLLConfig(population_size=2, freeze_nonlora=True),
        Categorical(mlp((2,))),
        optax.sgd(1.0),
    )
    timestep = Timestep(obs=jnp.ones((2, 3)), reward=jnp.zeros(2))
    state, _ = algorithm.init(jax.random.key(0), timestep)
    assert state.vectors == ()
    assert [layer.path for layer in state.layers] == [("layers_1",)]


def test_pretrained_params_are_the_starting_point():
    network = mlp((4, 2))
    obs = jnp.ones((4, 3))
    params = network.init(jax.random.key(7), obs)["params"]
    algorithm = EGGROLL(
        EGGROLLConfig(population_size=2), Categorical(network), optax.sgd(1.0), params=params
    )
    state, _ = algorithm.init(jax.random.key(0), Timestep(obs=obs, reward=jnp.zeros(4)))
    jax.tree.map(np.testing.assert_array_equal, state.params, params)
