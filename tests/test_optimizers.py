import jax
import jax.numpy as jnp
import numpy as np
import pytest

from boonta.optimizers import obgd


@pytest.mark.parametrize("delta", [-50.0, -0.3, 0.3, 50.0])
@pytest.mark.parametrize("kappa", [1.0, 2.0, 4.0])
def test_obgd_never_overshoots_the_td_error_of_a_linear_value(delta, kappa):
    features = jax.random.uniform(jax.random.key(0), (64,), minval=-1.0, maxval=1.0)
    weights = jnp.zeros(64)
    optimizer = obgd(learning_rate=1e6, kappa=kappa)

    updates, _ = optimizer.update(
        features, optimizer.init(weights), weights, delta=delta, decay=0.0
    )

    change = float(features @ updates)
    assert np.sign(change) == np.sign(delta)
    assert abs(change) <= abs(delta) / kappa + 1e-6


def test_obgd_decays_its_trace_and_forgets_it_at_zero_decay():
    optimizer = obgd()
    state = optimizer.init(jnp.zeros(2))
    for grads, decay in [([1.0, 0.0], 0.5), ([0.0, 1.0], 0.5)]:
        _, state = optimizer.update(jnp.array(grads), state, delta=0.0, decay=decay)
    np.testing.assert_allclose(state.trace, [0.5, 1.0])

    _, state = optimizer.update(jnp.array([0.0, 2.0]), state, delta=0.0, decay=0.0)
    np.testing.assert_allclose(state.trace, [0.0, 2.0])


def test_adaptive_obgd_stays_finite_from_a_zero_second_moment():
    optimizer = obgd(adaptive=True)
    weights = jnp.zeros(3)
    updates, state = optimizer.update(
        jnp.array([1.0, 0.0, -2.0]),
        optimizer.init(weights),
        weights,
        delta=3.0,
        decay=0.9,
    )
    assert np.isfinite(np.asarray(updates)).all()
    assert int(state.count) == 1
