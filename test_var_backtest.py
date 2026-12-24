import numpy as np
import pytest

from var_backtest import (christoffersen_test, ewma_normal_var, filtered_historical_var, historical_var, kupiec_test,
                          normal_var, student_t_var)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(3)


def test_methods_agree_on_normal_returns(rng):
    past = rng.normal(0, 0.01, 200000)
    for method in (normal_var, student_t_var, historical_var):
        assert abs(method(past, 0.99) - 0.02326) < 0.0004


def test_fat_tails_raise_var_at_99_but_not_at_95(rng):
    past = rng.standard_t(4, 200000) * 0.01
    assert student_t_var(past, 0.99) > normal_var(past, 0.99)
    assert historical_var(past, 0.99) > normal_var(past, 0.99)
    assert historical_var(past, 0.95) < normal_var(past, 0.95)


def test_only_ewma_methods_react_quickly_to_a_volatile_market(rng):
    calm = rng.normal(0, 0.01, 500)
    shocked = calm.copy()
    shocked[-10:] *= 4
    for method in (ewma_normal_var, filtered_historical_var):
        assert method(shocked, 0.99) > 1.7 * method(calm, 0.99)
    assert normal_var(shocked, 0.99) < 1.3 * normal_var(calm, 0.99)


@pytest.mark.parametrize("exceptions, days, accepted", [
    # Limits of the 95% acceptance region published in Jorion, Value at Risk
    (4, 1000, False), (5, 1000, True), (16, 1000, True), (17, 1000, False), (6, 255, True), (7, 255, False),
])
def test_kupiec_acceptance_region(exceptions, days, accepted):
    assert (kupiec_test(exceptions, days, 0.99) > 0.05) == accepted


def test_christoffersen_detects_clusters(rng):
    independent = rng.random(5000) < 0.05
    clustered = np.zeros(5000, dtype=bool)
    clustered[100:225] = clustered[3000:3125] = True
    assert christoffersen_test(independent) > 0.05
    assert christoffersen_test(clustered) < 0.001
