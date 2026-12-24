# Portfolio Optimizer: Efficient Frontier, Out-of-Sample Test and VaR Backtest
![CI](https://github.com/alibrahimov/portfolio-optimizer/actions/workflows/ci.yml/badge.svg)

## Overview
Builds a long-only mean-variance frontier for four large-cap stocks (AAPL, MSFT, NVDA, AMZN) and picks the portfolio with the highest Sharpe ratio. Then it checks two things: does that portfolio still look good on data it has not seen, and does its Value at Risk hold up day by day?

**Short answer:** the Sharpe ratio falls from 1.12 in sample to 0.96 out of sample, and simple equal weights do better (1.05). For VaR, the normal model has twice as many 99% exceptions as it should. Scaling past shocks to current volatility works best, but still understates the 99% loss.

## Method
1. **Frontier** (`portfolio_optimizer.py`): maximise `expected return − γ × variance` for 50 values of risk aversion γ on 2018–2023 daily data, with weights summing to 1 and no short positions (`cvxpy`). The chosen portfolio has the highest return / volatility. Its 20-day 95% VaR comes from 10,000 simulated paths of normal returns.
2. **Out-of-sample test** (`walk_forward.py`): every 21 days the weights are estimated on the previous 756 days only and held for the next 21 days, with 5 bp costs on traded notional. Compared with minimum variance and equal weights, on the four stocks and on nine US sector ETFs.
3. **VaR backtest** (`var_backtest.py`): one-day 95% and 99% VaR of the walk-forward portfolio for 3,510 days (January 2013 to December 2026). Each day the current weights are applied to the previous 500 days of returns. Five methods are compared with the Kupiec test (is the number of exceptions right?) and the Christoffersen test (are exceptions independent, or do they come in clusters?).

## Results

### In sample
![Efficient frontier](results/portfolio_frontier.png)

| Metric | Value |
| :--- | ---: |
| Weights | AAPL 34.8%, MSFT 37.4%, NVDA 27.7%, AMZN 0% |
| Expected annual return | 36.5% |
| Annual volatility | 32.6% |
| Sharpe ratio (rf = 0) | 1.12 |
| 20-day 95% VaR | 11.7% |

### Out of sample
![Out-of-sample growth](results/walk_forward.png)

Sharpe ratio after costs:

| Portfolio | 4 stocks, 2018–2023 | 4 stocks, 2013–2026 | 9 sector ETFs, 2018–2023 | 9 sector ETFs, 2013–2026 |
| :--- | ---: | ---: | ---: | ---: |
| Max Sharpe | 0.96 | 1.16 | 0.55 | 0.66 |
| Minimum variance | 0.92 | 1.10 | 0.49 | 0.74 |
| Equal weights | **1.05** | **1.23** | **0.62** | **0.84** |

Equal weights win in all four cases. Three years of returns say little about future returns, so the optimiser mostly buys what went up recently. The four stocks were picked with hindsight, which makes the sector ETFs, all listed since 1998, the fairer test.

### VaR backtest
![VaR backtest](results/var_backtest.png)

| Method | 95%: exceptions | Kupiec p | Christoffersen p | 99%: exceptions | Kupiec p | Christoffersen p | 99%: most in 250 days |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Expected* | *175.5* | | | *35.1* | | | *2.5* |
| Normal | 189 | 0.30 | 0.001 | 72 | < 0.001 | 0.02 | 17 |
| Student-t | 204 | 0.03 | 0.002 | 60 | < 0.001 | 0.02 | 14 |
| Historical | 206 | 0.02 | 0.15 | 55 | 0.002 | 0.07 | 13 |
| EWMA normal | 172 | 0.79 | 0.22 | 63 | < 0.001 | 0.45 | 10 |
| Filtered historical | 195 | 0.14 | 0.33 | 51 | 0.01 | 0.22 | 8 |

A p-value below 0.05 means the method fails that test.

- **At 95%** the two methods that follow current volatility (EWMA normal and filtered historical) pass both tests. The normal model gets the number of exceptions right, but they cluster in crises.
- **At 99%** every method understates the loss. The normal model is the worst: 72 exceptions instead of 35, and 17 of them within 250 days, when 10 already means the Basel red zone.
- **Filtered historical** simulation comes closest at 99% and its exceptions do not cluster.

## Tests
`pytest` checks that the frontier weights are long-only and fully invested, that future returns cannot change past weights, that max-Sharpe matches the closed-form answer for uncorrelated assets, that the VaR methods agree on normal data and separate on fat tails, and that the Kupiec test reproduces the acceptance region published in Jorion's *Value at Risk*.

## Limitations
- The first table is in-sample and the four stocks are known winners, so its expected return is not a forecast.
- Long-only, monthly rebalancing and a flat 5 bp cost.
- Only the one-day VaR is backtested. For 20 days, overlapping windows leave too few independent observations.

The scripts download prices from Yahoo Finance through `yfinance`. The results shown were computed on 24 December 2026 and can change slightly with the download date.

## How to Run
```bash
git clone https://github.com/alibrahimov/portfolio-optimizer.git
cd portfolio-optimizer
pip install -r requirements.txt
python portfolio_optimizer.py
python walk_forward.py
python var_backtest.py
python -m pytest -q
```
