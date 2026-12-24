import numpy as np
import pandas as pd
import pytest

import walk_forward as wf


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(1)
    values = rng.normal([0.0008, 0.0004, 0.0002], [0.02, 0.01, 0.008], size=(wf.TRAIN_WINDOW + 100, 3))
    return pd.DataFrame(values, index=pd.bdate_range("2010-01-04", periods=len(values)), columns=list("ABC"))


def test_max_sharpe_matches_the_closed_form_for_uncorrelated_assets():
    # Uncorrelated assets: the best weights are proportional to mean / variance, here 2.5 to 5
    mean, sd = np.array([0.001, 0.0005]), np.array([0.02, 0.01])
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    returns = pd.DataFrame(np.tile(mean + signs * sd, (200, 1)))
    assert np.allclose(wf.max_sharpe(returns), [1 / 3, 2 / 3], atol=0.03)


def test_no_look_ahead(returns):
    start = returns.index[wf.TRAIN_WINDOW]
    base, _ = wf.walk_forward(returns, wf.max_sharpe, start)
    changed = returns.copy()
    changed.iloc[wf.TRAIN_WINDOW + 50:] *= -3
    again, _ = wf.walk_forward(changed, wf.max_sharpe, start)
    pd.testing.assert_series_equal(base.iloc[:50], again.iloc[:50])


def test_weights_are_fully_invested_every_day(returns):
    _, weights = wf.walk_forward(returns, wf.min_variance, returns.index[wf.TRAIN_WINDOW])
    assert np.allclose(weights.sum(axis=1), 1)
    assert (weights.values >= 0).all()


def test_first_day_pays_the_cost_of_the_initial_purchase(returns):
    r, _ = wf.walk_forward(returns, wf.equal_weight, returns.index[wf.TRAIN_WINDOW])
    assert abs(r.iloc[0] - (returns.iloc[wf.TRAIN_WINDOW].mean() - wf.COST_BPS / 10000)) < 1e-12
