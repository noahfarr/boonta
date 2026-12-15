"""EGGROLL's mirrored perturbations for any Flax network.

This follows the official EGGROLL implementation (ESHyperscale/HyperscaleES,
`noiser/eggroll.py`), with Flax modules in place of its own model classes:

- every kernel of an `nn.Dense` or `nn.DenseGeneral` the network calls, viewed
  as an (n_in, n_out) matrix, gets a low-rank direction A Bᵀ / √rank, where
  one standard normal draw of shape (n_out + n_in, rank) holds B in its first
  n_out rows and A in the rest;
- every parameter with at most one axis, such as a bias or a norm scale, gets
  a full-rank standard normal direction;
- every other parameter, such as an embedding or a convolution kernel, is left
  alone.

Each parameter leaf has its own key, split from the generation's key in tree
order, then folded with the epoch of noise and the pair's index. Members 2p
and 2p+1 share pair p's direction with signs + and -.

`discover` traces the network once to find its Dense layers, `sample` draws
an epoch's directions, `perturb` adds one member's low-rank directions
through `nn.intercept_methods`, `shift` adds its full-rank ones to the
parameters, and `estimate` sums the directions weighted per pair.
"""

import re
from math import prod
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct
from flax.traverse_util import flatten_dict, unflatten_dict

from boonta.utils.typing import Array, Key, PyTree

Path = tuple[str, ...]


class Layer(NamedTuple):
    path: Path
    scope: Path
    in_ndim: int


@struct.dataclass(frozen=True)
class Directions:
    inputs: dict[Path, Array]
    outputs: dict[Path, Array]
    vectors: dict[Path, Array]


def _contracted_ndim(module: nn.Module, x: Array) -> int:
    if isinstance(module, nn.Dense):
        return 1
    if module.batch_dims:
        raise ValueError(
            f"Cannot perturb {module.path}, a DenseGeneral with batch_dims."
        )
    axis = module.axis if isinstance(module.axis, tuple) else (module.axis,)
    axis = tuple(sorted(a % x.ndim for a in axis))
    if axis != tuple(range(x.ndim - len(axis), x.ndim)):
        raise ValueError(
            f"Cannot perturb {module.path}, because it contracts non-trailing axes {axis}."
        )
    return len(axis)


def _is_dense_call(context) -> bool:
    return context.method_name == "__call__" and isinstance(
        context.module, (nn.Dense, nn.DenseGeneral)
    )


def _selected(path: Path, include: str | None, exclude: str | None) -> bool:
    name = "/".join(path)
    return (include is None or re.search(include, name) is not None) and (
        exclude is None or re.search(exclude, name) is None
    )


def discover(
    network: nn.Module,
    variables: PyTree,
    *args,
    include: str | None = None,
    exclude: str | None = None,
    **kwargs,
) -> tuple[Layer, ...]:
    """The Dense layers `network.apply(variables, *args, **kwargs)` calls.

    Each layer is found by tracing once and matching the kernel it reads to a
    leaf of `variables["params"]`, so its `path` is where its parameters live
    even when the module's own `scope` differs, as under `nn.share_scope`.
    `include` and `exclude` are regular expressions searched in the path
    joined by "/". Kernels stacked by a lifted transform, such as `nn.scan` or
    `nn.vmap` over params, match no leaf and are refused.
    """
    found = {}

    def trace(variables, *args):
        paths = {
            id(leaf): path for path, leaf in flatten_dict(variables["params"]).items()
        }

        def record(next_fun, call_args, call_kwargs, context):
            outputs = next_fun(*call_args, **call_kwargs)
            if _is_dense_call(context):
                module = context.module
                kernel = paths.get(id(module.get_variable("params", "kernel")))
                if kernel is None:
                    raise ValueError(
                        (
                            f"Cannot perturb {'/'.join(module.scope.path)}, because its kernel is "
                            "stacked by a lifted transform such as nn.scan or nn.vmap."
                        )
                    )
                found[kernel[:-1]] = Layer(
                    kernel[:-1],
                    module.scope.path,
                    _contracted_ndim(module, call_args[0]),
                )
            return outputs

        with nn.intercept_methods(record):
            return network.apply(variables, *args, **kwargs)

    jax.eval_shape(trace, variables, *args)
    return tuple(
        layer
        for _, layer in sorted(found.items())
        if _selected(layer.path, include, exclude)
    )


def vector_paths(
    params: PyTree, include: str | None = None, exclude: str | None = None
) -> tuple[Path, ...]:
    """The parameter leaves with at most one axis, filtered like `discover`."""
    return tuple(
        path
        for path, leaf in sorted(flatten_dict(params).items())
        if jnp.ndim(leaf) <= 1 and _selected(path, include, exclude)
    )


def sample(
    key: Key,
    params: PyTree,
    layers: tuple[Layer, ...],
    vectors: tuple[Path, ...],
    pairs: int,
    rank: int,
    epoch: Array | int = 0,
) -> Directions:
    """Every pair's directions for one epoch of noise."""
    flat = flatten_dict(params)
    leaves = [
        tuple(entry.key for entry in path)
        for path, _ in jax.tree_util.tree_flatten_with_path(
            params, is_leaf=lambda leaf: isinstance(leaf, nn.meta.AxisMetadata)
        )[0]
    ]
    leaf_keys = dict(zip(leaves, jax.random.split(key, len(leaves))))

    def draw(path, shape, dtype):
        epoch_key = jax.random.fold_in(leaf_keys[path], epoch)
        return jax.vmap(
            lambda pair: jax.random.normal(
                jax.random.fold_in(epoch_key, pair), shape, dtype
            )
        )(jnp.arange(pairs))

    inputs, outputs = {}, {}
    for layer in layers:
        path = (*layer.path, "kernel")
        kernel = flat[path]
        n_in = prod(kernel.shape[: layer.in_ndim])
        n_out = prod(kernel.shape[layer.in_ndim :])
        factors = draw(path, (n_out + n_in, rank), kernel.dtype)
        outputs[layer.path] = factors[:, :n_out].transpose(0, 2, 1)
        inputs[layer.path] = factors[:, n_out:] * rank**-0.5
    return Directions(
        inputs=inputs,
        outputs=outputs,
        vectors={
            path: draw(path, flat[path].shape, flat[path].dtype) for path in vectors
        },
    )


def perturb(layers: tuple[Layer, ...], directions: Directions, sigma: float | Array):
    """An interceptor adding sigma times one member's low-rank directions.

    `directions` holds a single member's factors, without the pair axis.
    """
    by_scope = {
        layer.scope: (directions.inputs[layer.path], directions.outputs[layer.path])
        for layer in layers
    }

    def intercept(next_fun, args, kwargs, context):
        outputs = next_fun(*args, **kwargs)
        factors = (
            by_scope.get(context.module.scope.path) if _is_dense_call(context) else None
        )
        if factors is None:
            return outputs
        a, b = factors
        delta = (args[0].reshape(-1, a.shape[0]) @ a) @ b
        return (outputs + sigma * delta.reshape(outputs.shape)).astype(outputs.dtype)

    return intercept


def shift(params: PyTree, directions: Directions, sigma: float | Array) -> PyTree:
    """params with sigma times one member's full-rank directions added."""
    flat = flatten_dict(params)
    for path, direction in directions.vectors.items():
        flat[path] = (flat[path] + sigma * direction).astype(flat[path].dtype)
    return unflatten_dict(flat)


def estimate(params: PyTree, directions: Directions, weights: Array) -> PyTree:
    """The sum over pairs of weights times directions, shaped like params.

    Parameters without a direction get zeros.
    """
    flat = flatten_dict(params)
    total = {path: jnp.zeros_like(leaf) for path, leaf in flat.items()}
    for path, inputs in directions.inputs.items():
        kernel = (*path, "kernel")
        total[kernel] = (
            jnp.einsum("p,pir,pro->io", weights, inputs, directions.outputs[path])
            .reshape(flat[kernel].shape)
            .astype(flat[kernel].dtype)
        )
    for path, direction in directions.vectors.items():
        total[path] = jnp.tensordot(weights, direction, axes=1).astype(flat[path].dtype)
    return unflatten_dict(total)
