"""Data loading and construction of targets and predictors.

Sources (copies committed under data/raw so results are reproducible):
  * Bank of England nominal zero-coupon gilt curve, month-end (Anderson-Sleath spline),
    https://www.bankofengland.co.uk/statistics/yield-curves
  * UK-MD monthly macro database (Goulet Coulombe, Marcellino & Stevanovic, 2021),
    October 2026 vintage, transformed to stationarity by the authors,
    https://www.stevanovic.uqam.ca/DS_UKMD.html

Conventions
  * Yields are continuously compounded, stored in decimals internally.
  * All returns reported in percent.
  * Index = month-end dates. "Origin" t = date at which a forecast is made.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

MATURITIES = list(range(2, 11))          # excess-return maturities (years)
FWD_COLS = [f"f{n}" for n in range(1, 11)]
XR_COLS = [f"xr{n}" for n in MATURITIES]
H = 12                                   # holding period in months

# UK-MD series grouped by economic category (by position in data_description.xlsx).
MACRO_GROUPS = {
    "Labour": range(1, 26),
    "Output": range(26, 45),
    "Consumption": range(45, 50),
    "Prices": list(range(50, 63)) + list(range(107, 112)),
    "Trade": range(63, 77),
    "FX & commodities": range(77, 83),
    "Money, credit & rates": range(83, 98),
    "Equity & sentiment": range(98, 107),
}

PUBLICATION_LAG = 2   # months between reference month and availability


# --------------------------------------------------------------------------- yields
def _read_spot_sheet(path: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="4. spot curve", header=None)
    r = raw.index[raw[0].astype(str).str.contains("years")][0]
    mats = raw.iloc[r, 1:].astype(float).values
    body = raw.iloc[r + 1:]
    dates = pd.to_datetime(body[0], errors="coerce")
    body = body[dates.notna()]
    out = pd.DataFrame(body.iloc[:, 1:].astype(float).values,
                       index=pd.to_datetime(body[0]), columns=mats)
    return out


def load_spot_curve() -> pd.DataFrame:
    """Month-end nominal spot curve, decimals, maturities on a 0.5y grid."""
    files = sorted(glob.glob(os.path.join(RAW, "GLC Nominal month end data_*.xlsx")))
    frames = [_read_spot_sheet(f) for f in files]
    spot = pd.concat(frames).sort_index()
    spot = spot[~spot.index.duplicated(keep="last")]
    spot.index = spot.index + pd.offsets.MonthEnd(0)
    spot = spot.loc[:, (spot.columns >= 1.0) & (spot.columns <= 10.0)]
    # The 1y point is missing for Oct-Nov 1972; start the sample in Jan 1973.
    spot = spot.loc["1973-01-31":]
    if spot.isna().any().any():
        raise ValueError("Missing values in 1-10y spot curve")
    return spot / 100.0


def interp_yields(spot: pd.DataFrame, taus: np.ndarray) -> pd.DataFrame:
    """Linear interpolation of the curve across maturity, date by date."""
    grid = spot.columns.values.astype(float)
    vals = np.vstack([np.interp(taus, grid, row) for row in spot.values])
    return pd.DataFrame(vals, index=spot.index, columns=taus)


def build_bond_panel(spot: pd.DataFrame):
    """Forward rates (predictors) and 12-month log excess returns (targets).

    xr^(n)_{t->t+12} = n*y^(n)_t - (n-1)*y^(n-1)_{t+12} - y^(1)_t
    f^(n)_t          = n*y^(n)_t - (n-1)*y^(n-1)_t   (f^(1) = y^(1))
    xr is indexed by the ORIGIN t; it only becomes known at t+12.
    """
    y = spot[[float(n) for n in range(1, 11)]].copy()
    y.columns = range(1, 11)
    fwd = pd.DataFrame(index=y.index)
    fwd["f1"] = y[1]
    for n in range(2, 11):
        fwd[f"f{n}"] = n * y[n] - (n - 1) * y[n - 1]
    xr = pd.DataFrame(index=y.index)
    for n in MATURITIES:
        xr[f"xr{n}"] = n * y[n] - (n - 1) * y[n - 1].shift(-H) - y[1]
    return fwd * 100, xr * 100, y * 100


SPREAD_COLS = [f"s{n}" for n in range(2, 11)] + ["y1_gap"]


def stationary_yield_features(fwd: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Level-free version of the forward-rate predictors.

    UK rates fell from ~13% to ~0% over the sample, so the *level* of forward
    rates is non-stationary and regressions on it extrapolate badly out of sample.
    We keep the curve's shape (forward spreads f^(n) - f^(1), n = 2..10) and replace
    the level by the gap between the 1y rate and its trailing 5-year mean
    (computed from past data only).
    """
    out = pd.DataFrame(index=fwd.index)
    for n in range(2, 11):
        out[f"s{n}"] = fwd[f"f{n}"] - fwd["f1"]
    out["y1_gap"] = fwd["f1"] - fwd["f1"].rolling(window).mean()
    return out.dropna()


def build_tranche_returns(spot: pd.DataFrame) -> dict:
    """Monthly log excess returns of a bond bought at origin t with maturity n,
    funded at the 1y rate locked at t.  Returns {n: DataFrame[origin x k=1..12]}.
    The 12 monthly returns sum exactly to the annual excess return xr^(n)_t.
    """
    taus = np.round(np.arange(1.0, 10.0 + 1e-9, 1 / 12), 6)
    yi = interp_yields(spot, taus)
    logp = -yi.values * taus  # log zero-coupon prices, date x tau
    idx = {round(t, 6): j for j, t in enumerate(taus)}
    y1 = yi[1.0].values
    T = len(spot)
    out = {}
    for n in MATURITIES:
        r = np.full((T, H), np.nan)
        for t in range(T - H):
            for k in range(1, H + 1):
                tau_now = round(n - k / 12, 6)
                tau_prev = round(n - (k - 1) / 12, 6)
                r[t, k - 1] = (logp[t + k, idx[tau_now]] - logp[t + k - 1, idx[tau_prev]]
                               - y1[t] / 12)
        out[n] = pd.DataFrame(r * 100, index=spot.index, columns=range(1, H + 1))
    return out


# --------------------------------------------------------------------------- macro
def load_macro() -> tuple[pd.DataFrame, dict]:
    """UK-MD transformed panel aligned to information available at each origin.

    * keep series observed continuously from 1998-01 (drops 11 late starters
      and one discontinued series);
    * lag by PUBLICATION_LAG months so the value used at origin t is one that
      had been published by t (avoids look-ahead from release delays);
    * remaining ragged-edge gaps are forward-filled (last published value).
    """
    tr = pd.read_csv(os.path.join(RAW, "tr_uk_md.csv")).drop(columns=["Unnamed: 0"])
    tr["Date"] = pd.to_datetime(tr["Date"]) + pd.offsets.MonthEnd(0)
    tr = tr.set_index("Date")
    names = list(tr.columns)                      # same order as description Ids
    pos_group = {}
    for g, ids in MACRO_GROUPS.items():
        for i in ids:
            pos_group[names[i - 1]] = g
    s = tr.loc["1998-01-31":]
    first = s.apply(lambda c: c.first_valid_index())
    last = s.apply(lambda c: c.last_valid_index())
    keep = first[(first == s.index[0])].index
    keep = [c for c in keep if last[c] >= pd.Timestamp("2025-12-31")
            and s.loc[:"2025-12-31", c].notna().all()]
    m = tr[keep].loc["1998-01-31":]
    m = m.shift(PUBLICATION_LAG, freq="ME")          # available at origin t
    m = m.ffill()
    groups = {c: pos_group[c] for c in keep}
    return m, groups


def load_all():
    spot = load_spot_curve()
    fwd, xr, y = build_bond_panel(spot)
    tranche = build_tranche_returns(spot)
    macro, groups = load_macro()
    return dict(spot=spot, fwd=fwd, xr=xr, yields=y, tranche=tranche,
                macro=macro, groups=groups)


if __name__ == "__main__":
    d = load_all()
    print(d["fwd"].tail(3).round(2))
    print(d["xr"].dropna().describe().round(2))
    tr5 = d["tranche"][5].sum(axis=1)
    print("tranche telescoping max abs err:",
          float((tr5 - d["xr"]["xr5"]).abs().max()))
    print("macro", d["macro"].shape, d["macro"].index.min(), d["macro"].index.max())
    print(pd.Series(d["groups"]).value_counts())
