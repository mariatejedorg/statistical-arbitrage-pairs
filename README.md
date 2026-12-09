# 🔗 Statistical Arbitrage: Cointegrated Pairs

> Find cointegrated stock pairs with an Engle-Granger test written by hand, trade them out of sample and net of costs, and ask the question most pairs-trading backtests skip: does the Sharpe ratio survive the correction for how many pairs were tried before picking these?

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-OLS%20%26%20ADF%20by%20hand-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-energy%20stocks-blueviolet)
![tests](https://github.com/mariatejedorg/statistical-arbitrage-pairs/actions/workflows/tests.yml/badge.svg)

---

## What it does

Takes twelve US energy stocks (integrated majors, producers, refiners and services, all exposed to the same oil factor) and walks through ten years of prices in blocks: a **formation window** of one year, where every pair is tested for cointegration and the fastest mean-reverting ones are chosen with their parameters frozen, followed by a **trading window** of six months, where those pairs are traded on z-score bands with transaction costs. The trading window never took part in the selection. Then the blocks roll forward.

It then measures whether the result is skill or luck: the Sharpe the pairs had when they were picked against the Sharpe they delivered afterwards, the probabilistic Sharpe ratio, the **deflated Sharpe ratio** for the 2,244 pairs tried, and a stationary-bootstrap confidence interval.

## Why this project is different from the rest of the portfolio

Projects 2 and 10 back-tested strategies; this one back-tests a strategy *and* the process of choosing it. Every statistical piece is written by hand (OLS, the augmented Dickey-Fuller statistic, MacKinnon's critical values, the Ornstein-Uhlenbeck fit, the probabilistic and deflated Sharpe ratios, the stationary bootstrap); `statsmodels` appears only in the tests, as an independent reference. Performance metrics are reused from Project 2 by path.

## Dashboard preview

| Out-of-sample equity | Sharpe when picked vs. afterwards |
|---|---|
| ![Equity](outputs/equity.png) | ![In vs out of sample](outputs/in_vs_out_of_sample.png) |

The interactive version is [`outputs/dashboard.html`](outputs/dashboard.html).

## Project structure

```
proyecto-19-arbitraje-estadistico/
├── config/arbitraje_estadistico.py   <- universe, windows, z-score bands, costs, bootstrap
├── src/
│   ├── cointegration.py   <- OLS, ADF statistic, MacKinnon critical values, Engle-Granger
│   ├── ou.py              <- spread as an AR(1): mean-reversion speed and half-life
│   ├── backtest.py        <- pair selection, z-score positions, walk-forward with costs
│   ├── overfitting.py     <- probabilistic and deflated Sharpe, stationary bootstrap
│   ├── data.py            <- adjusted closes (yfinance), one-day cache
│   ├── visualize.py       <- static PNGs for this README
│   ├── dashboard.py       <- interactive dashboard (Plotly)
│   └── main.py            <- runs everything; reuses Project 2's metrics
├── tests/                 <- 48 tests, offline
└── outputs/               <- dashboard.html, metrics.json, PNGs
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

Or from the workbench: `qw run arbitraje-estadistico`. Requires Project 2 (`proyecto-2-momentum-backtest`) as a sibling folder for its performance metrics.

## The method

**Engle-Granger.** Regress one log price on the other, `ln y = alpha + beta ln x + e`; `beta` is the hedge ratio. Then test the residuals for a unit root with the ADF regression `delta e_t = gamma e_(t-1) + phi delta e_(t-1) + error`. The critical values are stricter than an ordinary ADF test's, because `beta` was chosen precisely to make the residuals look stationary; they come from MacKinnon's (2010) response surfaces for two variables.

**Half-life.** The spread is read as an AR(1), `s_t = a + b s_(t-1) + e`, which is a discretely observed Ornstein-Uhlenbeck process with `theta = -ln b`. A deviation halves in `ln 2 / theta` days; only pairs with a half-life under 30 trading days are traded.

**Trading rules.** Long the spread (buy y, sell beta of x) when its z-score falls below −2, short above +2, flat once it is back inside ±0.5. Decided on day t's close, held from day t+1. Return per dollar of gross exposure, 10 bp cost per position change.

**Deflated Sharpe.** Trying many pairs and keeping the best inflates the Sharpe. The expected maximum Sharpe of N strategies with no skill and Sharpe variance V is

```
sqrt(V) * ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))     (gamma: Euler-Mascheroni)
```

The deflated Sharpe ratio is the probability that the true Sharpe exceeds *that*, not zero.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

- the ADF and Engle-Granger statistics match `statsmodels` to 1e-10, and the critical values to 0.005;
- on independent random walks the test finds a "pair" at its nominal 5% rate (with ordinary ADF critical values it would be over 25%);
- known hedge ratios and half-lives of synthetic pairs are recovered;
- rewriting any price after a date never changes the strategy's returns up to it;
- costs are charged on every position change;
- the expected-maximum formula matches a simulation of worthless strategies, and the deflated Sharpe falls as more pairs are tried;
- the probabilistic Sharpe penalises excess kurtosis and negative skew;
- on a synthetic universe with two genuine pairs the strategy works out of sample, and on pure noise nothing survives the deflation.

The tests run offline on synthetic data. Those that need Project 2 are skipped without it.

## Results

_(twelve US energy stocks, December 2016 to December 2026, 17 walk-forward windows, 13 of them with pairs traded)_

| | Value |
|---|---|
| Pairs tried (both directions, all windows) | 2,244 |
| Sharpe of the selected pairs inside their formation window | 2.92 |
| Expected maximum Sharpe by chance after 2,244 trials | 3.06 |
| Out-of-sample Sharpe, net of costs | −0.25 |
| Annual return, net / before costs | −2.2% / −1.9% |
| Maximum drawdown, net | −28.8% |
| Probabilistic Sharpe ratio (true Sharpe > 0) | 0.24 |
| Deflated Sharpe ratio | 0.000 |
| Bootstrap 95% interval for the Sharpe | [−0.80, 0.31] |

## Key findings

- **The strategy does not survive out of sample, not even before costs.** Pairs that looked excellent in their formation year lost money in the six months that followed, in most windows. Costs make it worse (−2.2% instead of −1.9% a year), but they are not the cause.
- **The in-sample Sharpe was exactly what luck predicts.** The selected pairs had a Sharpe of 2.92 when chosen; the best of 2,244 strategies with no skill at all would be expected to show 3.06. Picking the winners of a large search produces a high in-sample Sharpe by construction, which is why the deflated Sharpe is zero.
- **Cointegration found in one year is not a law.** The pairs chosen change almost completely from one window to the next (see the dashboard's hover labels): the oil factor ties these stocks together, but the stable linear relationship the strategy needs keeps breaking as refiners, producers and services react differently to each oil cycle.
- **The tests show the method works when the relationship is real.** On a synthetic universe with two genuine pairs the same code earns a Sharpe above 1 out of sample. The failure on real data is a finding about these stocks and this period, not a bug.

## Concepts to be able to explain in an interview

- **Correlation vs. cointegration**: two random walks can be highly correlated and drift apart forever; cointegration is about a linear combination being stationary, which is what makes a spread trade mean-revert.
- **Why Engle-Granger needs special critical values**: the first stage chooses `beta` to minimise the residual variance, which biases the ADF test towards finding stationarity.
- **Multiple testing and the deflated Sharpe ratio**: why a 3.0 in-sample Sharpe after trying thousands of pairs is evidence of nothing, and how to quantify it.
- **Walk-forward vs. in-sample back-testing**: parameters estimated on the same data they are evaluated on overstate performance; freezing them and trading forward is the honest version.
- **Half-life of mean reversion**: reading an AR(1) coefficient as days-to-halve, and why it decides whether a pair is tradable.
- **Limitations stated, not hidden**: survivorship bias (only stocks still listed today; Hess and Marathon Oil were acquired), no borrowing cost for the short leg, close-to-close execution.
