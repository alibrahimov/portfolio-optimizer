# Portfolio Optimizer: Efficient Frontier and Monte Carlo VaR
![CI](https://github.com/alibrahimov/portfolio-optimizer/actions/workflows/ci.yml/badge.svg)

## Overview
Builds a long-only mean-variance efficient frontier for four large-cap stocks (AAPL, MSFT, NVDA, AMZN, daily data 2018–2023), picks the portfolio with the highest Sharpe ratio and estimates its 20-day 95% Value at Risk by Monte Carlo simulation.

## Method
1. **Inputs:** mean daily returns and the covariance matrix of daily returns.
2. **Frontier:** maximise `expected return − γ × variance` for 50 values of risk aversion γ, with weights summing to 1 and no short positions (`cvxpy`).
3. **Portfolio choice:** the frontier point with the highest return / volatility (risk-free rate assumed 0).
4. **VaR:** simulate 10,000 paths of 20 daily returns from a multivariate normal distribution, compound them, and take the 5th percentile loss.

## Results

![Efficient frontier](results/portfolio_frontier.png)

| Metric | Value |
| :--- | ---: |
| Weights | AAPL 34.8%, MSFT 37.4%, NVDA 27.7%, AMZN 0% |
| Expected annual return | 36.5% |
| Annual volatility | 32.6% |
| Sharpe ratio (rf = 0) | 1.12 |
| 20-day 95% VaR | 11.7% |

## Limitations
- Mean returns and covariance are estimated on the same 2018–2023 data, so the frontier is in-sample and the expected return is optimistic.
- Normal returns understate tail risk; a historical or Student-t simulation would give a larger VaR.

## How to Run
```bash
git clone https://github.com/alibrahimov/portfolio-optimizer.git
cd portfolio-optimizer
pip install -r requirements.txt
python portfolio_optimizer.py
python -m pytest -q
```
