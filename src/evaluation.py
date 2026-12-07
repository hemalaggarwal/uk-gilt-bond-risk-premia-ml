"""Statistical and economic evaluation of forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from data import H, MATURITIES, XR_COLS

GAMMA = 5.0
W_BOUNDS = (-1.0, 2.0)


# ----------------------------------------------------------------- statistics
def newey_west_se(x: np.ndarray, lags: int) -> float:
    """HAC standard error of the sample mean (Bartlett kernel)."""
    x = np.asarray(x) - np.mean(x)
    T = len(x)
    lr = x @ x / T
    for l in range(1, lags + 1):
        lr += 2 * (1 - l / (lags + 1)) * (x[l:] @ x[:-l]) / T
    return np.sqrt(lr / T)


def r2_oos(y, f, b) -> float:
    """Campbell-Thompson out-of-sample R^2 vs the historical-mean benchmark (%)."""
    return 100 * (1 - np.sum((y - f) ** 2) / np.sum((y - b) ** 2))


def clark_west(y, f, b, lags: int = H) -> float:
    """One-sided p-value of the Clark-West (2007) MSPE-adjusted test,
    H0: model does not improve on the nested benchmark. HAC(12) for overlap."""
    d = (y - b) ** 2 - ((y - f) ** 2 - (f - b) ** 2)
    tstat = d.mean() / newey_west_se(d, lags)
    return 1 - stats.norm.cdf(tstat)


def add_ew(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EW"] = df[XR_COLS].mean(axis=1)
    return df


def r2_table(res: dict, start=None, end=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = add_ew(res["actual"]).loc[start:end]
    b = add_ew(res["preds"]["Hist. mean"]).loc[start:end]
    r2, pv = {}, {}
    for name, p in res["preds"].items():
        if name == "Hist. mean":
            continue
        f = add_ew(p).loc[start:end]
        r2[name] = {c: r2_oos(y[c].values, f[c].values, b[c].values) for c in y}
        pv[name] = {c: clark_west(y[c].values, f[c].values, b[c].values) for c in y}
    cols = lambda d: d.rename(columns=lambda c: c.replace("xr", "") + "y" if c != "EW" else c)
    return cols(pd.DataFrame(r2).T), cols(pd.DataFrame(pv).T)


def stars(r2: pd.DataFrame, pv: pd.DataFrame) -> pd.DataFrame:
    s = pv.map(lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else "")
    return r2.round(1).astype(str) + s


def cum_sse_diff(res: dict, name: str, col: str = "EW") -> pd.Series:
    """Goyal-Welch plot: cumulative SSE(benchmark) - SSE(model). Rising = model better."""
    y = add_ew(res["actual"])[col]
    b = add_ew(res["preds"]["Hist. mean"])[col]
    f = add_ew(res["preds"][name])[col]
    return ((y - b) ** 2 - (y - f) ** 2).cumsum()


# ----------------------------------------------------------------- economics
def weights(res: dict, name: str, gamma=GAMMA, bounds=W_BOUNDS) -> pd.DataFrame:
    """Mean-variance weight in each n-year bond vs. the 1y risk-free asset.
    w = E[xr] / (gamma * Var[xr]); returns in %, so w = 100*mu/(gamma*var)."""
    mu = res["preds"][name] if name != "Buy & hold" else res["preds"]["Hist. mean"] * 0
    w = 100 * mu / (gamma * res["train_var"])
    if name == "Buy & hold":
        w = w * 0 + 1.0
    return w.clip(*bounds)


def cer_table(res: dict, models, gamma=GAMMA, bounds=W_BOUNDS) -> pd.DataFrame:
    """Annualised certainty-equivalent gain (in % p.a.) over the historical mean,
    computed on the (overlapping) annual portfolio excess returns, as in the paper."""
    y = res["actual"]

    def cer(name):
        rp = weights(res, name, gamma, bounds) * y
        rp = add_ew(rp)
        return rp.mean() - gamma / 2 * rp.var() / 100

    base = cer("Hist. mean")
    out = {m: cer(m) - base for m in models}
    t = pd.DataFrame(out).T
    return t.rename(columns=lambda c: c.replace("xr", "") + "y" if c != "EW" else c)


def strategy_monthly(res: dict, tranche: dict, name: str, cost_bp: float = 1.0,
                     gamma=GAMMA, bounds=W_BOUNDS) -> pd.DataFrame:
    """Implementable monthly P&L with 12 overlapping tranches (Jegadeesh-Titman).

    Each month a new tranche (1/12 of capital) takes weight w_t in a fresh n-year
    bond for 12 months, replacing the tranche that matures. Trading cost per leg
    = cost_bp basis points of yield x duration, i.e. cost_bp * n / 100 % of notional.
    Returns monthly log excess returns (%, net of costs), one column per maturity.
    """
    w = weights(res, name, gamma, bounds)
    origins = w.index
    out = {}
    for n, col in zip(MATURITIES, XR_COLS):
        r = tranche[n].reindex(origins)
        wn = w[col].values
        T = len(origins)
        gross = np.full(T, np.nan)
        cost = np.zeros(T)
        for m in range(12, T):          # month m ends at origins[m]; need 12 tranches
            gross[m] = np.mean([wn[m - k] * r.iloc[m - k][k] for k in range(1, 13)])
            new, old = wn[m - 1], (wn[m - 13] if m - 13 >= 0 else 0.0)
            cost[m] = (abs(new) + abs(old)) / 12 * cost_bp * n / 100
        out[col] = pd.Series(gross - cost, index=origins)
    df = pd.DataFrame(out).dropna()
    df["EW"] = df.mean(axis=1)
    return df


def perf_stats(r: pd.Series) -> dict:
    """r: monthly excess log returns in %."""
    ann_mean = 12 * r.mean()
    ann_vol = np.sqrt(12) * r.std()
    cum = r.cumsum()
    mdd = (cum - cum.cummax()).min()
    return {"Mean (% p.a.)": ann_mean, "Vol (% p.a.)": ann_vol,
            "Sharpe": ann_mean / ann_vol if ann_vol > 0 else np.nan,
            "Max drawdown (%)": mdd}


def turnover(res: dict, name: str, col: str) -> float:
    """Average annual two-sided turnover of the tranche strategy (x notional)."""
    w = weights(res, name)[col]
    legs = (w.abs() + w.shift(12).abs().fillna(0)) / 12
    return 12 * legs.iloc[12:].mean()
