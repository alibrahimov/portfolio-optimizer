"""Out-of-sample test of the max-Sharpe portfolio. Every 21 days the weights are estimated on the previous three years
only and held for the next 21 days. The result is compared with minimum variance and with equal weights."""
import os

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from portfolio_optimizer import TICKERS, TRADING_DAYS, efficient_frontier

UNIVERSES = {
    "4 tech stocks": TICKERS,
    "9 sector ETFs": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
}
START, TEST_START, END = "2009-06-01", "2013-01-07", "2026-12-19"
TRAIN_WINDOW = 756
REBALANCE = 21
COST_BPS = 5.0            # per unit of traded notional


def load_returns(tickers: list) -> pd.DataFrame:
    prices = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    return prices[tickers].dropna().pct_change().dropna()


def max_sharpe(returns: pd.DataFrame) -> np.ndarray:
    vols, rets, weights = efficient_frontier(returns.mean().values, returns.cov().values)
    return weights[int(np.argmax(rets / vols))]


def min_variance(returns: pd.DataFrame) -> np.ndarray:
    return efficient_frontier(returns.mean().values, returns.cov().values)[2][-1]     # highest risk aversion


def equal_weight(returns: pd.DataFrame) -> np.ndarray:
    return np.full(returns.shape[1], 1 / returns.shape[1])


RULES = {"Max Sharpe": max_sharpe, "Minimum variance": min_variance, "Equal weights": equal_weight}


def walk_forward(returns: pd.DataFrame, rule, test_start: str = TEST_START) -> tuple:
    """Daily portfolio returns after costs, and the weights held at the start of each day."""
    first = returns.index.searchsorted(pd.Timestamp(test_start))
    if first < TRAIN_WINDOW:
        raise ValueError("Not enough data before the test start")
    held = np.zeros(returns.shape[1])
    daily_returns, daily_weights = [], []
    for t in range(first, len(returns), REBALANCE):
        target = rule(returns.iloc[t - TRAIN_WINDOW: t])
        cost = np.abs(target - held).sum() * COST_BPS / 10000
        held = target
        for i, r in enumerate(returns.values[t: t + REBALANCE]):
            daily_weights.append(held)
            portfolio_return = held @ r
            daily_returns.append(portfolio_return - (cost if i == 0 else 0))
            held = held * (1 + r) / (1 + portfolio_return)          # weights drift with prices until the next rebalance
    index = returns.index[first:]
    return pd.Series(daily_returns, index=index), pd.DataFrame(daily_weights, index=index, columns=returns.columns)


def performance(r: pd.Series) -> dict:
    growth = (1 + r).cumprod()
    return {
        "Annual return": growth.iloc[-1] ** (TRADING_DAYS / len(r)) - 1,
        "Annual volatility": r.std() * np.sqrt(TRADING_DAYS),
        "Sharpe ratio (rf = 0)": r.mean() / r.std() * np.sqrt(TRADING_DAYS),
        "Max drawdown": (growth / growth.cummax() - 1).min(),
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)
    rows, curves = [], {}
    for universe, tickers in UNIVERSES.items():
        returns = load_returns(tickers)
        for name, rule in RULES.items():
            r, _ = walk_forward(returns, rule)
            curves[(universe, name)] = r
            for period, window in (("2018-2023", r.loc["2018":"2023"]), ("2013-2026", r)):
                rows.append({"Universe": universe, "Portfolio": name, "Period": period, **performance(window)})
    table = pd.DataFrame(rows).sort_values(["Period", "Universe"], ascending=[False, True], kind="stable")
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv("results/walk_forward.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, universe in zip(axes, UNIVERSES):
        for name in RULES:
            ax.plot((1 + curves[(universe, name)]).cumprod(), label=name)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_minor_formatter("{x:g}")
        ax.set_title(f"{universe}, out of sample")
        ax.set_ylabel("Growth of 1 (log scale)")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/walk_forward.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
