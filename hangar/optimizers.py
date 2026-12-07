"""What `config/optimizer/` builds: an optax optimizer behind the gradient
transformations of `optimizer/transforms`, with the learning rate of
`optimizer/schedule`."""

import jax
import optax
from hydra.utils import get_method
from optax.contrib._muon import MuonDimensionNumbers


def chain(transform: str, schedule, transforms=None, apply_if_finite=None, **settings):
    """`optax.chain(*transforms, transform(learning_rate=schedule, **settings))`.

    With `apply_if_finite` set, the whole chain skips any update whose gradients
    are not finite, and raises after that many in a row (`optax.apply_if_finite`).
    """
    optimizer = get_method(transform)(learning_rate=schedule, **settings)
    if transforms:
        optimizer = optax.chain(*transforms.values(), optimizer)
    if apply_if_finite is not None:
        optimizer = optax.apply_if_finite(optimizer, max_consecutive_errors=apply_if_finite)
    return optimizer


def matrices(params):
    """Muon orthogonalizes every parameter with two or more axes; Adam updates the rest."""
    return jax.tree.map(lambda p: MuonDimensionNumbers(-2, -1) if p.ndim >= 2 else None, params)
