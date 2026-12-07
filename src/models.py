"""Model zoo and leakage-safe hyper-parameter selection.

Every model is an sklearn estimator mapping features -> the 9 excess returns
(multi-output).  Scaling, PCA and PLS live inside the pipelines, so they are
fitted on training data only.

Hyper-parameters are chosen on a *purged* time-ordered validation split:
the last 15% of the training targets form the validation set (as in Bianchi
et al., 2021) and the 12 observations before it are dropped, because a 12-month
return target overlaps with the next 11 targets.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

VAL_FRAC = 0.15
GAP = 12


# ----------------------------------------------------------------- custom models
class SeedEnsembleMLP(BaseEstimator, RegressorMixin):
    """Average of MLPs trained from different random initialisations.

    Inputs and targets are standardised on the training sample. No early stopping
    (sklearn's early stopping uses a shuffled split, which would leak).
    """

    def __init__(self, hidden=(3,), alpha=1e-3, n_seeds=5, max_iter=500, lr=1e-3):
        self.hidden = hidden
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.max_iter = max_iter
        self.lr = lr

    def fit(self, X, Y):
        self.models_ = []
        for s in range(self.n_seeds):
            net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                               learning_rate_init=self.lr, max_iter=self.max_iter,
                               random_state=s, activation="relu", solver="adam")
            m = TransformedTargetRegressor(
                regressor=Pipeline([("sc", StandardScaler()), ("nn", net)]),
                transformer=StandardScaler())
            with warnings.catch_warnings():   # fixed iteration budget by design
                warnings.simplefilter("ignore", ConvergenceWarning)
                self.models_.append(m.fit(X, Y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


class GroupEnsembleMLP(BaseEstimator, RegressorMixin):
    """Bianchi et al.'s 'group ensembling' idea, simplified: one network on the
    forward rates and one per macro category; forecasts are averaged with
    equal weight (no cross-group interactions)."""

    def __init__(self, groups=None, hidden=(4,), alpha=1e-2, n_seeds=3, max_iter=500):
        self.groups = groups          # list of column-index arrays
        self.hidden = hidden
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.max_iter = max_iter

    def fit(self, X, Y):
        X = np.asarray(X)
        self.nets_ = [SeedEnsembleMLP(self.hidden, self.alpha, self.n_seeds,
                                      self.max_iter).fit(X[:, g], Y)
                      for g in self.groups]
        return self

    def predict(self, X):
        X = np.asarray(X)
        return np.mean([n.predict(X[:, g]) for n, g in zip(self.nets_, self.groups)],
                       axis=0)


# ----------------------------------------------------------------- specification
def _scaled(est):
    return Pipeline([("sc", StandardScaler()), ("m", est)])


def model_specs(n_fwd: int, n_macro: int = 0, groups=None) -> dict:
    """Returns {name: (estimator, param_grid)} for a given feature set.

    Feature columns are ordered [forward rates (n_fwd) | macro (n_macro)].
    """
    fwd_idx = list(range(n_fwd))
    mac_idx = list(range(n_fwd, n_fwd + n_macro))
    specs = {}

    if n_macro == 0:
        # Cochrane-Piazzesi (2005): OLS on the forward rates.
        specs["CP (OLS fwd)"] = (LinearRegression(), {})
        specs["PCR-3"] = (Pipeline([("sc", StandardScaler()), ("pca", PCA(3)),
                                    ("m", LinearRegression())]), {})
    else:
        # Ludvigson-Ng (2009) style: forward rates + 8 macro principal components.
        lnx = ColumnTransformer([("f", "passthrough", fwd_idx),
                                 ("m", Pipeline([("sc", StandardScaler()),
                                                 ("pca", PCA(8))]), mac_idx)])
        specs["LN (OLS fwd + 8 macro PCs)"] = (Pipeline([("x", lnx),
                                                          ("m", LinearRegression())]), {})

    specs["PLS"] = (_scaled(PLSRegression()), {"m__n_components": [1, 2, 3, 5]})
    specs["Ridge"] = (_scaled(Ridge()), {"m__alpha": list(np.logspace(-2, 4, 7))})
    specs["Lasso"] = (_scaled(Lasso(max_iter=20000)),
                      {"m__alpha": list(np.logspace(-3, 0, 7))})
    specs["Elastic net"] = (_scaled(ElasticNet(max_iter=20000)),
                            {"m__alpha": list(np.logspace(-3, 0, 7)),
                             "m__l1_ratio": [0.2, 0.5, 0.8]})
    specs["Random forest"] = (RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                    random_state=0),
                              {"max_depth": [2, 4, 6], "max_features": [0.33, 1.0]})
    specs["Extreme trees"] = (ExtraTreesRegressor(n_estimators=300, n_jobs=-1,
                                                  random_state=0),
                              {"max_depth": [2, 4, 6], "max_features": [0.33, 1.0]})
    specs["Boosted trees"] = (MultiOutputRegressor(GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.05, subsample=0.8, random_state=0), n_jobs=-1),
        {"estimator__max_depth": [1, 2, 3]})
    if n_macro == 0:
        specs["NN 1 layer (3)"] = (SeedEnsembleMLP(hidden=(3,)),
                                   {"alpha": [1e-3, 1e-1, 1.0]})
        specs["NN 2 layers (7,7)"] = (SeedEnsembleMLP(hidden=(7, 7)),
                                      {"alpha": [1e-3, 1e-1, 1.0]})
    else:
        specs["NN 2 layers (32,16)"] = (SeedEnsembleMLP(hidden=(32, 16)),
                                        {"alpha": [1e-1, 1.0, 10.0]})
        gidx = [np.array(fwd_idx)] + [np.array(g) for g in groups]
        specs["NN group ensemble"] = (GroupEnsembleMLP(groups=gidx),
                                      {"alpha": [1e-1, 1.0, 10.0]})
    return specs


# ----------------------------------------------------------------- selection
def _grid(param_grid: dict):
    if not param_grid:
        return [{}]
    keys = list(param_grid)
    return [dict(zip(keys, v)) for v in itertools.product(*param_grid.values())]


def fit_with_purged_validation(est, grid: dict, X: np.ndarray, Y: np.ndarray):
    """Select hyper-parameters on a purged hold-out, then refit on all data."""
    candidates = _grid(grid)
    best = candidates[0]
    if len(candidates) > 1:
        n = len(X)
        n_val = max(int(round(VAL_FRAC * n)), 12)
        tr_end = n - n_val - GAP
        Xtr, Ytr, Xva, Yva = X[:tr_end], Y[:tr_end], X[-n_val:], Y[-n_val:]
        best_loss = np.inf
        for p in candidates:
            m = clone(est).set_params(**p).fit(Xtr, Ytr)
            loss = np.mean((m.predict(Xva) - Yva) ** 2)
            if loss < best_loss:
                best, best_loss = p, loss
    return clone(est).set_params(**best).fit(X, Y), best
