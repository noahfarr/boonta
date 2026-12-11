import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh
from jax.sharding import PartitionSpec as P


def mesh(count: int, start: int = 0, model: int = 1) -> Mesh:
    devices = jax.devices()[start : start + count]
    assert len(devices) == count, (
        f"requested devices [{start}:{start + count}) but only "
        f"{jax.device_count()} exist"
    )
    assert count % model == 0, f"{count} devices do not split into model={model}"
    return jax.make_mesh(
        (count // model, model),
        ("data", "model"),
        axis_types=(AxisType.Explicit,) * 2,
        devices=devices,
    )


def get_partition_spec(tree, spec: P = P()):
    def visit(node):
        if isinstance(node, nn.Partitioned):
            return node.get_partition_spec()
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            paths, _ = jax.tree_util.tree_flatten_with_path(node, is_leaf=lambda child: child is not node)
            children = {key.name for (key, *_), _ in paths if isinstance(key, jax.tree_util.GetAttrKey)}
            children = children or {field.name for field in dataclasses.fields(node)}
            values = vars(node)
            return type(node)(**{
                field.name: get_partition_spec(values[field.name], field.metadata.get("partition_spec", spec))
                if field.name in children
                else values[field.name]
                for field in dataclasses.fields(node)
            })
        return spec if jnp.ndim(node) else P()

    return jax.tree.map(
        visit,
        tree,
        is_leaf=lambda node: isinstance(node, nn.Partitioned) or dataclasses.is_dataclass(node),
    )
