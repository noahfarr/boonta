import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAXTARI_SKIP_SPRITE_UPDATE", "1")
os.environ["XLA_FLAGS"] = (
    "--xla_force_host_platform_device_count=4 --xla_cpu_use_fusion_emitters=false "
    + os.environ.get("XLA_FLAGS", "")
)

import jax
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P
from zoo import shards_as


@pytest.fixture(autouse=True)
def forget_mesh():
    yield
    jax.set_mesh(None)


@pytest.fixture
def shards():
    def collect(leaf):
        return [np.asarray(shard.data) for shard in leaf.addressable_shards]

    return collect


@pytest.fixture
def assert_sharded():
    def check(leaf, mesh):
        assert shards_as(leaf, P("data")), (
            f"expected P('data'), got {leaf.sharding.spec}"
        )
        assert len(leaf.addressable_shards) == mesh.size
        rows, *rest = leaf.shape
        for shard in leaf.addressable_shards:
            assert shard.data.shape == (rows // mesh.size, *rest)

    return check


@pytest.fixture
def assert_replicated():
    def check(leaf, mesh):
        assert shards_as(leaf, P()), f"expected P(), got {leaf.sharding.spec}"
        copies = [np.asarray(shard.data) for shard in leaf.addressable_shards]
        assert len(copies) == mesh.size
        for copy in copies:
            np.testing.assert_array_equal(copy, copies[0])

    return check
