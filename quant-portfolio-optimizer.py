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
os.makedirs("results", exist_ok=True)

# yfinance now adjusts prices by default, so "Close" is the adjusted close
prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
prices = prices[TICKERS].dropna()
returns = prices.pct_change().dropna()

mu = returns.mean().values
cov = returns.cov().values
n = len(TICKERS)

# Efficient frontier: maximise return - gamma * risk for a range of risk aversions
w = cp.Variable(n)
gamma = cp.Parameter(nonneg=True)
prob = cp.Problem(cp.Maximize(mu @ w - gamma * cp.quad_form(w, cov)), [cp.sum(w) == 1, w >= 0])

frontier = []
for g in np.logspace(-2, 3, 50):
    gamma.value = g
    prob.solve()
    w_opt = np.clip(w.value, 0, None)
    w_opt = w_opt / w_opt.sum()
    ann_ret = (mu @ w_opt) * TRADING_DAYS
    ann_vol = np.sqrt(w_opt @ cov @ w_opt) * np.sqrt(TRADING_DAYS)
    frontier.append((ann_vol, ann_ret, w_opt))

vols = np.array([f[0] for f in frontier])
rets = np.array([f[1] for f in frontier])

# Pick the max-Sharpe portfolio on the frontier (risk-free rate assumed 0)
best = int(np.argmax(rets / vols))
w_best = frontier[best][2]

# Monte Carlo VaR for the chosen portfolio over a 20-day horizon
rng = np.random.default_rng(42)
sims = rng.multivariate_normal(mu, cov, size=(SIMULATIONS, HORIZON))   # (sims, days, assets)
port_daily = sims @ w_best                                             # (sims, days)
horizon_returns = np.prod(1 + port_daily, axis=1) - 1
var_95 = -np.percentile(horizon_returns, 5)

weights = pd.Series(w_best, index=TICKERS).round(4)
summary = pd.DataFrame({
    "Metric": ["Expected annual return", "Annual volatility", "Sharpe ratio (rf = 0)", f"{HORIZON}-day 95% VaR"],
    "Value": [rets[best], vols[best], rets[best] / vols[best], var_95],
}).round(4)

print("Max-Sharpe portfolio weights:")
print(weights.to_string())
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