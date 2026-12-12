import jax.numpy as jnp
import numpy as np
import pytest

from boonta.curricula import psr
from boonta.curricula.psr import PSR, Ledger, proportional, water_filling
from test_archive_auto_reset import archive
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


def pit(allocate, floor=0.0):
    return PSR(
        archive(),
        k=2.0,
        num_bins=4,
        max_depth=8,
        rate=0.5,
        floor=floor,
        gamma=0.99,
        gae_lambda=0.95,
        allocate=allocate,
    )


LEDGER = Ledger(
    reach=jnp.array([1.0, 0, 0, 0, 0, 0, 0, 1.0]),
    visits=jnp.ones(8),
    power=jnp.array([1.0, 0, 0, 0, 0, 0, 0, 3.0]),
)


def test_psr_weighs_bins_by_reach_times_power():
    np.testing.assert_allclose(pit(proportional).probabilities(LEDGER, jnp.array([0, 7])), [0.25, 0.75], rtol=1e-6)


def test_the_floor_keeps_part_of_the_probability_uniform():
    probabilities = pit(proportional, floor=0.5).probabilities(LEDGER, jnp.array([0, 7]))
    np.testing.assert_allclose(probabilities, [0.375, 0.625], rtol=1e-6)


def test_without_records_psr_is_as_uniform_as_usr():
    zeros = jnp.zeros(8)
    probabilities = pit(water_filling).probabilities(Ledger(zeros, zeros, zeros), jnp.array([0, 0, 0, 4, 7, -1]))
    np.testing.assert_allclose(probabilities, [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3, 0], rtol=1e-6)


@pytest.mark.parametrize("allocate", [proportional, water_filling])
def test_psr_places_its_share_of_envs_at_every_rollout(allocate):
    state, logs = replay(
        psr.make, max_depth=16, rate=0.1, floor=0.1, gamma=0.99, gae_lambda=0.95, allocate=allocate
    )
    assert_placed_and_restored(state, logs)
    assert np.isfinite(np.asarray(logs["replay/restore_reach"])).all()
    assert float(state.pit_state.reach.sum()) > 0
