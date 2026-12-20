import os

import numpy as np
import pandas as pd
import yfinance as yf
import cvxpy as cp
import matplotlib.pyplot as plt

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN"]
START, END = "2018-01-01", "2024-01-01"
TRADING_DAYS = 252
HORIZON = 20          # VaR horizon in trading days
SIMULATIONS = 10000


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, n_points: int = 50):
    """Long-only mean-variance frontier. Returns annual vols, annual returns and weights."""
    n = len(mu)
    w = cp.Variable(n)
    gamma = cp.Parameter(nonneg=True)
    prob = cp.Problem(cp.Maximize(mu @ w - gamma * cp.quad_form(w, cov)), [cp.sum(w) == 1, w >= 0])

    vols, rets, weights = [], [], []
    for g in np.logspace(-2, 3, n_points):
        gamma.value = g
        prob.solve()
        w_opt = np.clip(w.value, 0, None)
        w_opt = w_opt / w_opt.sum()
        rets.append((mu @ w_opt) * TRADING_DAYS)
        vols.append(np.sqrt(w_opt @ cov @ w_opt) * np.sqrt(TRADING_DAYS))
        weights.append(w_opt)
    return np.array(vols), np.array(rets), np.array(weights)


def monte_carlo_var(mu: np.ndarray, cov: np.ndarray, weights: np.ndarray, horizon: int = HORIZON,
                    simulations: int = SIMULATIONS, level: float = 0.95, seed: int = 42) -> float:
    """VaR of the portfolio over `horizon` days, as a positive loss fraction."""
    rng = np.random.default_rng(seed)
    sims = rng.multivariate_normal(mu, cov, size=(simulations, horizon))   # (sims, days, assets)
    port_daily = sims @ weights                                           # (sims, days)
    horizon_returns = np.prod(1 + port_daily, axis=1) - 1
    return -np.percentile(horizon_returns, (1 - level) * 100)


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # yfinance now adjusts prices by default, so "Close" is the adjusted close
    prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    returns = prices[TICKERS].dropna().pct_change().dropna()
    mu, cov = returns.mean().values, returns.cov().values

    vols, rets, weights = efficient_frontier(mu, cov)
    best = int(np.argmax(rets / vols))          # max-Sharpe portfolio, risk-free rate assumed 0
    var_95 = monte_carlo_var(mu, cov, weights[best])

    summary = pd.DataFrame({
        "Metric": ["Expected annual return", "Annual volatility", "Sharpe ratio (rf = 0)", f"{HORIZON}-day 95% VaR"],
        "Value": [rets[best], vols[best], rets[best] / vols[best], var_95],
    }).round(4)

    print("Max-Sharpe portfolio weights:")
    print(pd.Series(weights[best], index=TICKERS).round(4).to_string())
    print()
    print(summary.to_string(index=False))
    summary.to_csv("results/portfolio_optimizer.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(vols, rets, label="Efficient frontier")
    plt.scatter(vols[best], rets[best], color="red", zorder=3, label="Max-Sharpe portfolio")
    plt.xlabel("Annual volatility")
    plt.ylabel("Expected annual return")
    plt.title("Efficient Frontier (AAPL, MSFT, NVDA, AMZN, 2018-2023)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/portfolio_frontier.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()