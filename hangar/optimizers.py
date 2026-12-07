"""What `config/optimizer/` builds: an optax optimizer behind the gradient
transformations of `optimizer/transforms`, with the learning rate of
`optimizer/schedule`."""

import jax
import optax
from hydra.utils import get_method
from optax.contrib._muon import MuonDimensionNumbers


def chain(transform: str, schedule, transforms=None, **settings):
    """`optax.chain(*transforms, transform(learning_rate=schedule, **settings))`."""
    optimizer = get_method(transform)(learning_rate=schedule, **settings)
    if not transforms:
        return optimizer
    return optax.chain(*transforms.values(), optimizer)


def matrices(params):
    """Muon orthogonalizes every parameter with two or more axes; Adam updates the rest."""
    return jax.tree.map(lambda p: MuonDimensionNumbers(-2, -1) if p.ndim >= 2 else None, params)
