"""Backtest of the one-day VaR of the walk-forward max-Sharpe portfolio. Each day the current weights are applied to
the previous 500 days of asset returns, VaR is estimated in five ways and compared with the next day's return."""
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

from portfolio_optimizer import TICKERS
from walk_forward import load_returns, max_sharpe, walk_forward

WINDOW = 500
DECAY = 0.94              # RiskMetrics daily decay factor


# ---------- VaR methods: past portfolio returns in, positive loss out ----------

def normal_var(past: np.ndarray, level: float) -> float:
    return -(past.mean() + past.std(ddof=1) * stats.norm.ppf(1 - level))


def student_t_var(past: np.ndarray, level: float) -> float:
    """Same mean and variance as the sample, degrees of freedom from the sample kurtosis."""
    excess_kurtosis = max(stats.kurtosis(past), 0.1)
    df = 4 + 6 / excess_kurtosis
    return -(past.mean() + past.std(ddof=1) * np.sqrt((df - 2) / df) * stats.t.ppf(1 - level, df))


def historical_var(past: np.ndarray, level: float) -> float:
    return -np.quantile(past, 1 - level)


def ewma_volatility(past: np.ndarray) -> np.ndarray:
    """Volatility forecast for each day of the window and, as the last element, for tomorrow."""
    variance = np.empty(len(past) + 1)
    variance[0] = past.var()
    for i, r in enumerate(past):
        variance[i + 1] = DECAY * variance[i] + (1 - DECAY) * r ** 2
    return np.sqrt(variance)


def ewma_normal_var(past: np.ndarray, level: float) -> float:
    return -ewma_volatility(past)[-1] * stats.norm.ppf(1 - level)


def filtered_historical_var(past: np.ndarray, level: float) -> float:
    """Past returns are divided by the volatility of their day, and their quantile is scaled to tomorrow's volatility."""
    vol = ewma_volatility(past)
    return -vol[-1] * np.quantile(past / vol[:-1], 1 - level)


METHODS = {
    "Normal": normal_var,
    "Student-t": student_t_var,
    "Historical": historical_var,
    "EWMA normal": ewma_normal_var,
    "Filtered historical": filtered_historical_var,
}


# ---------- Tests ----------

def log_likelihood(successes: int, failures: int, p: float) -> float:
    return (successes * np.log(p) if successes else 0) + (failures * np.log(1 - p) if failures else 0)


def kupiec_test(exceptions: int, days: int, level: float) -> float:
    """p-value of the hypothesis that the exception rate is 1 - level."""
    expected, observed = 1 - level, exceptions / days
    lr = -2 * (log_likelihood(exceptions, days - exceptions, expected)
               - log_likelihood(exceptions, days - exceptions, observed))
    return stats.chi2.sf(lr, 1)


def christoffersen_test(hits: np.ndarray) -> float:
    """p-value of the hypothesis that an exception today does not change the chance of one tomorrow."""
    before, after = hits[:-1].astype(bool), hits[1:].astype(bool)
    n00, n01 = np.sum(~before & ~after), np.sum(~before & after)
    n10, n11 = np.sum(before & ~after), np.sum(before & after)
    pooled = (n01 + n11) / len(before)
    after_calm = n01 / (n00 + n01) if n00 + n01 else 0
    after_exception = n11 / (n10 + n11) if n10 + n11 else 0
    lr = -2 * (log_likelihood(n01 + n11, n00 + n10, pooled)
               - log_likelihood(n01, n00, after_calm) - log_likelihood(n11, n10, after_exception))
    return stats.chi2.sf(max(lr, 0), 1)


def rolling_var(returns: pd.DataFrame, weights: pd.DataFrame, level: float) -> pd.DataFrame:
    """VaR forecast for every day in `weights`, one column per method."""
    values, rows = returns.values, []
    first = returns.index.get_loc(weights.index[0])
    for i, w in enumerate(weights.values, start=first):
        past = values[i - WINDOW: i] @ w
        rows.append([method(past, level) for method in METHODS.values()])
    return pd.DataFrame(rows, index=weights.index, columns=list(METHODS))


def summarise(var: pd.DataFrame, realised: pd.Series, level: float) -> pd.DataFrame:
    rows = []
    for method in var:
        hits = (realised < -var[method]).values
        rows.append({
            "Level": f"{level:.0%}",
            "Method": method,
            "Average VaR": var[method].mean(),
            "Exceptions": hits.sum(),
            "Expected": round(len(hits) * (1 - level), 1),
            "Kupiec p-value": kupiec_test(hits.sum(), len(hits), level),
            "Christoffersen p-value": christoffersen_test(hits),
            "Worst 250 days": int(pd.Series(hits.astype(int)).rolling(250).sum().max()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs("results", exist_ok=True)
    returns = load_returns(TICKERS)
    _, weights = walk_forward(returns, max_sharpe)
    realised = (returns.loc[weights.index] * weights).sum(axis=1)

    forecasts = {level: rolling_var(returns, weights, level) for level in (0.95, 0.99)}
    table = pd.concat([summarise(var, realised, level) for level, var in forecasts.items()], ignore_index=True)
    print(f"{len(realised)} days, {realised.index[0].date()} to {realised.index[-1].date()}")
    print(table.round(4).to_string(index=False))
    table.round(4).to_csv("results/var_backtest.csv", index=False)

    var = forecasts[0.99].loc["2019-07":"2022"]
    r = realised.loc[var.index]
    plt.figure(figsize=(11, 5))
    plt.bar(r.index, r * 100, width=1.5, color="lightgrey", label="Daily return")
    for method, color in (("Normal", "tab:blue"), ("Filtered historical", "tab:orange")):
        plt.plot(-var[method] * 100, color=color, label=f"99% VaR, {method.lower()}")
        hits = r[r < -var[method]]
        plt.scatter(hits.index, hits * 100, s=22, color=color, zorder=3)
    plt.ylabel("%")
    plt.title("99% VaR and exceptions (dots), July 2019 to December 2022")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/var_backtest.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
