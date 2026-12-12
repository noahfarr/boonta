import jax.numpy as jnp
import numpy as np
import pytest

from boonta.curricula import psr
from boonta.curricula.psr import proportional, water_filling
from test_usr import assert_placed_and_restored, replay

FILLED = jnp.array([True, True, False, True])
WORTH = jnp.array([4.0, 1.0, 9.0, 1.0])


def test_proportional_follows_the_worth_of_the_filled_bins():
    np.testing.assert_allclose(proportional(WORTH, jnp.zeros(4), 3.0, FILLED), [4 / 6, 1 / 6, 0, 1 / 6])


def test_water_filling_with_nothing_committed_follows_the_square_root_of_worth():
    np.testing.assert_allclose(
        water_filling(WORTH, jnp.zeros(4), 3.0, FILLED), [0.5, 0.25, 0, 0.25], atol=1e-5
    )


def test_water_filling_skips_a_bin_the_start_distribution_already_fills():
    committed = jnp.array([3.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        water_filling(WORTH, committed, 3.0, FILLED), [0, 0.5, 0, 0.5], atol=1e-5
    )


def test_allocations_fall_back_to_uniform_without_worth():
    for allocate in (proportional, water_filling):
        np.testing.assert_allclose(
            allocate(jnp.zeros(4), jnp.zeros(4), 3.0, FILLED), [1 / 3, 1 / 3, 0, 1 / 3]
        )


@pytest.mark.parametrize("allocate", [proportional, water_filling])
def test_psr_places_its_share_of_envs_at_every_rollout(allocate):
    state, logs = replay(psr.make, num_lengths=16, floor=0.1, gamma=0.99, gae_lambda=0.95, allocate=allocate)
    assert_placed_and_restored(state, logs)
    assert bool(state.pit_state.scored.any())
    assert int((state.pit_state.lengths >= 0).sum()) > 0
