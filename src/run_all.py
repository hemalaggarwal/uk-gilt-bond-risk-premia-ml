"""Reproduce every table and figure in the manuscript.

    python src/run_all.py            # uses cached forecasts if present
    python src/run_all.py --rerun    # re-estimates everything (~45-60 min on 2 CPUs)

Outputs: results/tables/*.csv|.md, results/figures/*.png, results/cache/*.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
import evaluation as ev
import models
from backtest import run_oos

ROOT = data.ROOT
CACHE = os.path.join(ROOT, "results", "cache")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
for p in (CACHE, TAB, FIG):
    os.makedirs(p, exist_ok=True)

OOS_LONG = "1990-01-31"      # exercise 1: yields only, long sample
OOS_MACRO = "2008-01-31"     # exercise 2: macro panel starts 1998
OOS_REGIME = "2002-01-31"    # regime check: ~8 years of post-1993 training data
REFIT_EVERY = 12
ML_MODELS = ["Ridge", "Lasso", "Elastic net", "Random forest", "Extreme trees",
             "Boosted trees"]
COMBO = "Combination (ML avg.)"

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


# ----------------------------------------------------------------- experiments
def experiments(d):
    S = data.stationary_yield_features(d["fwd"])
    M = d["macro"]
    g = pd.Series(d["groups"])
    XM = S.join(M, how="inner")
    gidx = [[S.shape[1] + list(M.columns).index(c) for c in g[g == k].index]
            for k in g.unique()]
    return {
        # Replication as in the paper: raw forward-rate levels.
        "E1_levels": (d["fwd"], models.model_specs(10), OOS_LONG),
        # Main specification: level-free yield-curve features.
        "E1_spreads": (S, models.model_specs(S.shape[1]), OOS_LONG),
        # Same window as the macro exercise, yields only (clean incremental test).
        "E2_yields": (S.loc["1998-03-31":], models.model_specs(S.shape[1]), OOS_MACRO),
        # Yields + UK-MD macro panel.
        "E2_macro": (XM, models.model_specs(S.shape[1], M.shape[1], gidx), OOS_MACRO),
        # Regime check: train only on the inflation-targeting era (from Jan 1993).
        "E1_post1993": (S.loc["1993-01-31":], models.model_specs(S.shape[1]), OOS_REGIME),
    }


def get_results(d, rerun: bool):
    out = {}
    for name, (X, specs, start) in experiments(d).items():
        path = os.path.join(CACHE, f"{name}.pkl")
        if os.path.exists(path) and not rerun:
            with open(path, "rb") as f:
                out[name] = pickle.load(f)
            continue
        print(f"Running {name} ({X.shape[1]} features, OOS from {start})", flush=True)
        res = run_oos(X, d["xr"], specs, start, refit_every=REFIT_EVERY)
        res["feature_names"] = list(X.columns)
        with open(path, "wb") as f:
            pickle.dump(res, f)
        out[name] = res
    for res in out.values():                          # ex-ante equal-weight combination
        res["preds"][COMBO] = sum(res["preds"][m] for m in ML_MODELS) / len(ML_MODELS)
    return out


# ----------------------------------------------------------------- tables
def save(df: pd.DataFrame, name: str, floatfmt=".2f"):
    df.to_csv(os.path.join(TAB, f"{name}.csv"))
    with open(os.path.join(TAB, f"{name}.md"), "w") as f:
        f.write(df.to_markdown(floatfmt=floatfmt))


def make_tables(R, d):
    for name, res in R.items():
        r2, pv = ev.r2_table(res)
        save(r2, f"r2oos_{name}", ".1f")
        save(pv, f"cw_pvalues_{name}", ".3f")
        save(ev.stars(r2, pv), f"r2oos_stars_{name}")
        models_ = [m for m in res["preds"] if m != "Hist. mean"] + ["Buy & hold"]
        save(ev.cer_table(res, models_), f"cer_gain_{name}")

    # Implementable strategies (main spec + macro), EW and 10y, 1bp cost.
    for name in ["E1_spreads", "E2_yields", "E2_macro"]:
        res = R[name]
        rows = {}
        for m in ["Hist. mean", "Buy & hold"] + [k for k in res["preds"] if k != "Hist. mean"]:
            s = ev.strategy_monthly(res, d["tranche"], m, cost_bp=1.0)
            for col in ["EW", "xr10"]:
                st = ev.perf_stats(s[col])
                st["Turnover (x/yr)"] = (ev.turnover(res, m, "xr10") if col == "xr10" else
                                         np.mean([ev.turnover(res, m, c) for c in data.XR_COLS]))
                rows[(m, "EW" if col == "EW" else "10y")] = st
        t = pd.DataFrame(rows).T
        t.index.names = ["Model", "Bond"]
        save(t.sort_index(level=1, sort_remaining=False), f"strategy_{name}")

    # Robustness 1: sub-periods (R2oos, EW portfolio).
    sub = {"E1_spreads": [("1990", "2007"), ("2008", "2021"), ("2022", "2025")],
           "E2_macro": [("2008", "2014"), ("2015", "2021"), ("2022", "2025")],
           "E2_yields": [("2008", "2014"), ("2015", "2021"), ("2022", "2025")]}
    for name, periods in sub.items():
        cols = {}
        for a, b in periods:
            r2, pv = ev.r2_table(R[name], a, b)
            cols[f"{a}-{b}"] = ev.stars(r2, pv)["EW"]
        save(pd.DataFrame(cols), f"robust_subperiods_{name}")

    # Robustness 2: risk aversion, weight bounds, trading costs (main spec, EW).
    res = R["E1_spreads"]
    keep = ["Ridge", "Lasso", "Elastic net", "NN 1 layer (3)", COMBO, "Buy & hold"]
    rob = {}
    for lab, gam, bnd in [("gamma=3", 3, (-1, 2)), ("gamma=5 (base)", 5, (-1, 2)),
                          ("gamma=10", 10, (-1, 2)), ("w in [0,1.5]", 5, (0, 1.5))]:
        rob[lab] = ev.cer_table(res, keep, gam, bnd)["EW"]
    for c in [0.0, 1.0, 3.0]:
        rob[f"Sharpe, cost {c:g}bp"] = pd.Series(
            {m: ev.perf_stats(ev.strategy_monthly(res, d["tranche"], m, c)["EW"])["Sharpe"]
             for m in keep + ["Hist. mean"]})
    save(pd.DataFrame(rob), "robust_economic_E1_spreads")

    # Robustness 3: regime check. Same forecast window (2002-2025), training from
    # 1978 (full history) vs from 1993 (inflation-targeting era only).
    reg = {}
    for name, lab in [("E1_spreads", "Train from 1978"), ("E1_post1993", "Train from 1993")]:
        for a, b in [("2002", "2007"), ("2008", "2021"), ("2022", "2025"), ("2002", "2025")]:
            r2, pv = ev.r2_table(R[name], a, b)
            reg[(lab, f"{a}-{b}")] = ev.stars(r2, pv)["EW"]
    save(pd.DataFrame(reg), "robust_regime_E1")

    # Data summary.
    xr = d["xr"].dropna()
    desc = xr.describe().T[["mean", "std", "min", "max"]]
    desc["AR(12)"] = [xr[c].autocorr(12) for c in xr]
    save(desc, "summary_excess_returns")


# ----------------------------------------------------------------- figures
def make_figures(R, d):
    # 1. Yield levels: the non-stationarity problem.
    y = d["yields"][[1, 5, 10]]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for c in y:
        ax.plot(y.index, y[c], lw=1, label=f"{c}y")
    ax.axvspan(pd.Timestamp(OOS_LONG), y.index[-1], color="grey", alpha=0.12,
               label="Out-of-sample")
    ax.set_ylabel("Zero-coupon yield (%)")
    ax.legend(frameon=False, ncol=4)
    ax.set_title("UK nominal gilt yields, 1973-2026")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_yields.png")); plt.close(fig)

    # 2. R2oos by maturity: levels vs spreads (main models).
    sel = ["Ridge", "Lasso", "Elastic net", "Extreme trees", "NN 1 layer (3)", COMBO]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, name, ttl in [(axes[0], "E1_levels", "Forward-rate levels (paper spec.)"),
                          (axes[1], "E1_spreads", "Level-free features (main spec.)")]:
        r2, _ = ev.r2_table(R[name])
        for m in sel + (["CP (OLS fwd)"]):
            ax.plot(range(2, 11), r2.loc[m].iloc[:9].clip(lower=-60), marker="o", ms=3,
                    lw=1, label=m)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(ttl); ax.set_xlabel("Maturity (years)")
    axes[0].set_ylabel(r"$R^2_{oos}$ (%) vs hist. mean (floored at -60)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_r2oos_by_maturity.png")); plt.close(fig)

    # 3. Cumulative SSE difference (Goyal-Welch), EW portfolio.
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for m in ["Lasso", "NN 1 layer (3)", COMBO, "Extreme trees"]:
        axes[0].plot(ev.cum_sse_diff(R["E1_spreads"], m), lw=1, label=m)
    for name, lab in [("E2_yields", "Yields only"), ("E2_macro", "Yields + macro")]:
        for m, ls in [(COMBO, "-"), ("Lasso", "--")]:
            axes[1].plot(ev.cum_sse_diff(R[name], m), lw=1, ls=ls, label=f"{lab}: {m}")
    for ax, t in zip(axes, ["Exercise 1: yields only, 1990-2025",
                            "Exercise 2: adding UK macro, 2008-2025"]):
        ax.axhline(0, color="k", lw=0.6); ax.set_title(t); ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Cum. SSE(hist. mean) - SSE(model)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_cum_sse.png")); plt.close(fig)

    # 4. Strategy cumulative net excess return (EW, 1bp costs).
    fig, ax = plt.subplots(figsize=(7, 3))
    for m in ["Hist. mean", "Buy & hold", "Lasso", "NN 1 layer (3)", COMBO]:
        s = ev.strategy_monthly(R["E1_spreads"], d["tranche"], m, 1.0)["EW"]
        ax.plot(s.cumsum(), lw=1, label=m)
    ax.set_ylabel("Cum. log excess return (%)")
    ax.set_title("Mean-variance gilt strategy (EW 2-10y, net of 1bp costs)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_strategy.png")); plt.close(fig)

    # 5. Interpretability: permutation importance on the last training window.
    res = R["E1_spreads"]
    X, Y = res["X_last_train"]
    cut = int(len(X) * 0.85)
    imp = {}
    for m in ["Lasso", "NN 1 layer (3)", "Extreme trees"]:
        est = res["fitted_last"][m]
        pi = permutation_importance(est, X[cut:], Y[cut:], n_repeats=20, random_state=0,
                                    scoring="neg_mean_squared_error")
        imp[m] = pd.Series(pi.importances_mean, index=res["feature_names"])
    imp = pd.DataFrame(imp)
    imp = imp / imp.abs().sum()
    save(imp, "importance_E1_spreads", ".3f")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    imp.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("Share of permutation importance"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Which yield-curve features drive forecasts (last training window)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_importance.png")); plt.close(fig)

    # 6. Macro group importance (extreme trees, exercise 2).
    res = R["E2_macro"]
    X, Y = res["X_last_train"]
    names = res["feature_names"]
    groups = {**{c: "Yield curve" for c in names[:10]}, **d["groups"]}
    est = res["fitted_last"]["Extreme trees"]
    cut = int(len(X) * 0.85)
    base = np.mean((est.predict(X[cut:]) - Y[cut:]) ** 2)
    rng = np.random.default_rng(0)
    gi = {}
    for gname in sorted(set(groups.values())):
        cols = [i for i, c in enumerate(names) if groups[c] == gname]
        losses = []
        for _ in range(20):
            Xp = X[cut:].copy()
            perm = rng.permutation(len(Xp))
            Xp[:, cols] = Xp[perm][:, cols]
            losses.append(np.mean((est.predict(Xp) - Y[cut:]) ** 2) - base)
        gi[gname] = np.mean(losses)
    gi = pd.Series(gi).sort_values()
    save(gi.to_frame("MSE increase"), "importance_groups_E2_macro", ".3f")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    gi.plot.barh(ax=ax)
    ax.set_xlabel("Increase in validation MSE when group is permuted")
    ax.set_title("Extreme trees: importance by feature group")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_group_importance.png")); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    d = data.load_all()
    R = get_results(d, args.rerun)
    make_tables(R, d)
    make_figures(R, d)
    print("Done. Tables in results/tables, figures in results/figures.")
