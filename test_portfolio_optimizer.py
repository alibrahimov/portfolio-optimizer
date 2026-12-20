import numpy as np

from portfolio_optimizer import efficient_frontier, monte_carlo_var


def test_frontier_weights_are_long_only_and_fully_invested():
    mu = np.array([0.0008, 0.0005, 0.0003])
    cov = np.diag([0.0004, 0.0002, 0.0001])
    _, _, weights = efficient_frontier(mu, cov, n_points=10)
    assert np.all(weights >= -1e-8)
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_var_matches_normal_quantile_for_one_asset():
    # One asset, zero mean, 1% daily volatility, 1-day horizon: 95% VaR should be about 1.645%
    var = monte_carlo_var(np.array([0.0]), np.array([[0.0001]]), np.array([1.0]),
                          horizon=1, simulations=200000)
    assert abs(var - 0.01645) < 0.0005