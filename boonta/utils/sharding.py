import dataclasses
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.experimental.layout import Layout, with_layout_constraint
from jax.sharding import AxisType, Mesh
from jax.sharding import PartitionSpec as P


def mesh(num_devices: int, offset: int = 0, model: int = 1) -> Mesh:
    devices = jax.devices()[offset : offset + num_devices]
    assert len(devices) == num_devices, (
        f"Requested devices [{offset}:{offset + num_devices}), but only "
        f"{jax.device_count()} exist."
    )
    assert num_devices % model == 0, (
        f"Cannot split {num_devices} devices into model={model}."
    )
    return jax.make_mesh(
        (num_devices // model, model),
        ("data", "model"),
        axis_types=(AxisType.Explicit,) * 2,
        devices=devices,
    )


def get_partition_spec(tree, spec: P = P()):
    def visit(node):
        if hasattr(type(node), "partition_spec"):
            return node.partition_spec(spec)
        if isinstance(node, nn.Partitioned):
            return node.get_partition_spec()
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            paths, _ = jax.tree_util.tree_flatten_with_path(
                node, is_leaf=lambda child: child is not node
            )
            children = {
                key.name
                for (key, *_), _ in paths
                if isinstance(key, jax.tree_util.GetAttrKey)
            }
            children = children or {field.name for field in dataclasses.fields(node)}
            values = vars(node)
            return type(node)(
                **{
                    field.name: get_partition_spec(
                        values[field.name], field.metadata.get("partition_spec", spec)
                    )
                    if field.name in children
                    else values[field.name]
                    for field in dataclasses.fields(node)
                }
            )
        return spec if jnp.ndim(node) else P()

    return jax.tree.map(
        visit,
        tree,
        is_leaf=lambda node: (
            isinstance(node, nn.Partitioned) or dataclasses.is_dataclass(node)
        ),
    )


def keep_layout(tree, partition_spec):
    def pin(leaf):
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.extended):
            return leaf
        return with_layout_constraint(leaf, Layout(tuple(range(leaf.ndim))))

    return jax.shard_map(
        partial(jax.tree.map, pin), in_specs=(partition_spec,), out_specs=partition_spec
    )(tree)
