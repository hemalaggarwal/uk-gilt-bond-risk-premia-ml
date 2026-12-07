# Bond Risk Premia with Machine Learning: Evidence from UK Gilts

AI for Finance capstone (Type B: replication), MiF A-1, IE Business School.

Replicates the out-of-sample design of Bianchi, Büchner & Tamoni (2021, *Review of Financial
Studies* 34(2), 1046-1089) and applies it to UK nominal gilts (1973-2026) and a UK monthly
macro panel (UK-MD).

## Quick start

**Google Colab:** open `capstone.ipynb` and run all cells. The notebook clones this repo and
installs the requirements.

**Locally:**

```bash
pip install -r requirements.txt
python src/run_all.py           # rebuilds every table and figure from cached forecasts (~1 min)
python src/run_all.py --rerun   # re-estimates all models from scratch (~45-60 min, 2 CPUs)
```

Every number in the manuscript is written to `results/tables/` and every figure to
`results/figures/`. All randomness is seeded.

## Data (copies in `data/raw/`, so results do not depend on future revisions)

| Data | Source | Use |
|---|---|---|
| Nominal zero-coupon gilt curve, month-end, 1970-2026 | Bank of England, [yield curve data](https://www.bankofengland.co.uk/statistics/yield-curves) | Yields, forward rates, 12-month excess returns, monthly holding returns |
| UK-MD, October 2026 vintage (`tr_uk_md.csv`, already transformed to stationarity) | Goulet Coulombe, Marcellino & Stevanovic (2021), [UK-MD](https://www.stevanovic.uqam.ca/DS_UKMD.html) | 99 macro series, 8 groups, 1998-2026 |

## Design

| Element | Choice |
|---|---|
| Target | 12-month log excess return on 2-10y zero-coupon gilts, plus an equal-weighted (EW) portfolio |
| Predictors | E1-levels: 10 forward rates (paper spec.). E1-spreads (main): 9 forward spreads + 1y rate gap to its trailing 5y mean. E2: + 99 UK-MD series |
| Out-of-sample | Expanding window. E1 forecasts 1990-01 to 2025-11. E2 forecasts 2008-01 to 2025-11. Regime check: training from 1993 only, forecasts 2002-01 to 2025-11 |
| Leakage controls | At origin t only targets realised by t are used (y_s with s ≤ t-12). Macro data lagged 2 months for publication delays. Scaling, PCA and PLS fitted inside the training window |
| Tuning | Re-estimation and hyper-parameter selection every 12 months on a time-ordered validation set (last 15%), purged by 12 months |
| Models | Hist. mean (benchmark), Cochrane-Piazzesi OLS, Ludvigson-Ng OLS, PCR, PLS, ridge, lasso, elastic net, random forest, extreme trees, boosted trees, MLPs (seed ensembles), group-ensembled MLP, equal-weight ML combination |
| Statistics | Campbell-Thompson R²oos, Clark-West test with Newey-West(12) errors |
| Economics | Mean-variance investor (γ = 5, weights in [-1, 2]): certainty-equivalent gains. Implementable 12-tranche strategy: Sharpe, drawdown, turnover, costs |

## Repository layout

```
src/data.py        data loading, targets, features (no look-ahead)
src/models.py      model zoo, purged validation
src/backtest.py    recursive out-of-sample engine
src/evaluation.py  R2oos, Clark-West, CER, strategy P&L
src/run_all.py     runs everything, writes results/
capstone.ipynb     Colab entry point with all tables and figures
```

## Generative AI disclosure

Claude (Anthropic) was used to help write and debug code and to check the methodology.
All design choices, results and interpretation were reviewed by the author.
