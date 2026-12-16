import jax
from jax.experimental.layout import Layout, with_layout_constraint
from jax.sharding import AxisType

from boonta.utils.typing import Array, PyTree


def pin(tree: PyTree) -> PyTree:
    def constrain(leaf: Array) -> Array:
        return with_layout_constraint(leaf, Layout(tuple(range(leaf.ndim))))

    def place(leaf: Array) -> Array:
        sharding = jax.typeof(leaf).sharding
        mesh = sharding.mesh
        if mesh.empty or mesh.size == 1:
            return constrain(leaf)
        if all(axis_type == AxisType.Explicit for axis_type in mesh.axis_types):
            return jax.shard_map(
                constrain, mesh=mesh, in_specs=sharding.spec, out_specs=sharding.spec
            )(leaf)
        return leaf

    return jax.tree.map(place, tree)
