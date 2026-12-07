"""Recursive (expanding-window) out-of-sample forecasting.

At each origin t the information set is {X_s : s <= t} and {y_s : s <= t-12}
(a 12-month return that starts at s is only observed at s+12). Models are
re-estimated, and hyper-parameters re-selected, every `refit_every` months
using only that information. Forecasts are made every month.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import H, XR_COLS
from models import fit_with_purged_validation


def run_oos(X: pd.DataFrame, Y: pd.DataFrame, specs: dict, oos_start: str,
            refit_every: int = 12, verbose: bool = True):
    data = X.join(Y, how="inner")
    Xv, Yv = data[X.columns].values, data[Y.columns].values
    dates = data.index
    target_known = ~np.isnan(Yv).any(axis=1)
    origins = [i for i, d in enumerate(dates)
               if d >= pd.Timestamp(oos_start) and target_known[i]]

    preds = {name: np.full((len(origins), len(XR_COLS)), np.nan) for name in specs}
    preds["Hist. mean"] = np.full((len(origins), len(XR_COLS)), np.nan)
    train_var = np.full((len(origins), len(XR_COLS)), np.nan)
    chosen = []
    fitted = {}
    last_fit = None
    t0 = time.time()
    for j, i in enumerate(origins):
        tr = np.arange(0, i - H + 1)                 # targets observed by date i
        if last_fit is None or i - last_fit >= refit_every:
            for name, (est, grid) in specs.items():
                fitted[name], best = fit_with_purged_validation(est, grid, Xv[tr], Yv[tr])
                chosen.append({"refit_date": dates[i], "model": name, **best})
            last_fit = i
            if verbose:
                print(f"  refit {dates[i].date()}  n_train={len(tr)}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
        x = Xv[i:i + 1]
        for name, m in fitted.items():
            preds[name][j] = np.asarray(m.predict(x)).ravel()
        preds["Hist. mean"][j] = Yv[tr].mean(axis=0)
        train_var[j] = Yv[tr].var(axis=0, ddof=1)

    idx = dates[origins]
    out = {k: pd.DataFrame(v, index=idx, columns=XR_COLS) for k, v in preds.items()}
    return dict(preds=out,
                actual=pd.DataFrame(Yv[origins], index=idx, columns=XR_COLS),
                train_var=pd.DataFrame(train_var, index=idx, columns=XR_COLS),
                params=pd.DataFrame(chosen),
                fitted_last=fitted,
                X_last_train=(Xv[np.arange(0, origins[-1] - H + 1)],
                              Yv[np.arange(0, origins[-1] - H + 1)]))
