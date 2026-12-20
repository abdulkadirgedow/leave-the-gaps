"""External imputers. All are fitted on the training (context) partition only."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge


class _Standardised:
    """Wrap an imputer so it works on train-standardised values (needed for kNN distances)."""

    def __init__(self, imp):
        self.imp = imp

    def fit(self, X):
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0)
        self.sd[self.sd == 0] = 1.0
        self.imp.fit((X - self.mu) / self.sd)
        return self

    def transform(self, X):
        return self.imp.transform((X - self.mu) / self.sd) * self.sd + self.mu


def make_imputer(name: str, X_tr: np.ndarray, seed: int):
    lo, hi = np.nanmin(X_tr, 0), np.nanmax(X_tr, 0)
    if name == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if name == "mice_default":   # as in the paper: unbounded Bayesian ridge, 10 iterations, single draw
        return IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=False,
                                random_state=seed, keep_empty_features=True)
    if name == "mice_clipped":   # range-clipped, median start, more iterations, on standardised scale
        return _Standardised(IterativeImputer(estimator=BayesianRidge(), max_iter=25, tol=1e-3,
                                              initial_strategy="median", sample_posterior=False,
                                              min_value=(lo - np.nanmean(X_tr, 0)) / _sd(X_tr),
                                              max_value=(hi - np.nanmean(X_tr, 0)) / _sd(X_tr),
                                              random_state=seed, keep_empty_features=True))
    if name == "knn":
        return _Standardised(KNNImputer(n_neighbors=5, keep_empty_features=True))
    if name == "missforest":     # as in the paper
        return IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, n_jobs=-1, random_state=seed),
                                max_iter=5, random_state=seed, keep_empty_features=True)
    if name == "missforest_big":
        return IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=100, n_jobs=-1, random_state=seed),
                                max_iter=10, random_state=seed, keep_empty_features=True)
    if name == "missforest_rf":  # closer to the original missForest (random forest)
        return IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, max_features="sqrt",
                                                                n_jobs=-1, random_state=seed),
                                max_iter=10, random_state=seed, keep_empty_features=True)
    raise ValueError(name)


def _sd(X):
    s = np.nanstd(X, 0)
    s[s == 0] = 1.0
    return s


def impute(name: str, Xtr_m: np.ndarray, Xte_m: np.ndarray, seed: int):
    imp = make_imputer(name, Xtr_m, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp.fit(Xtr_m)
        Xtr_i = imp.transform(Xtr_m) if np.isnan(Xtr_m).any() else Xtr_m.copy()
        Xte_i = imp.transform(Xte_m)
    return Xtr_i, Xte_i


def quality(X_true: np.ndarray, X_imp: np.ndarray, M: np.ndarray, X_tr_complete: np.ndarray) -> dict:
    """Imputation-quality and plausibility diagnostics on the masked cells of one partition."""
    if M.sum() == 0:
        return dict(rmse_std=np.nan, frac_out_of_range=np.nan, max_abs_z=np.nan)
    mu, sd = np.nanmean(X_tr_complete, 0), _sd(X_tr_complete)
    Zt, Zi = (X_true - mu) / sd, (X_imp - mu) / sd
    lo, hi = np.nanmin(X_tr_complete, 0), np.nanmax(X_tr_complete, 0)
    out = ((X_imp < lo) | (X_imp > hi)) & M
    return dict(rmse_std=float(np.sqrt(np.mean((Zt[M] - Zi[M]) ** 2))),
                frac_out_of_range=float(out.sum() / M.sum()),
                max_abs_z=float(np.max(np.abs(Zi[M]))))
