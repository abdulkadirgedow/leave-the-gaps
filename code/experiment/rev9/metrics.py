"""Discrimination, calibration and distribution-shift metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

EPS = 1e-6


def ece(y, p, bins=10, mass=False):
    if mass:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, bins + 1)
        edges[0], edges[-1] = -np.inf, np.inf
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for k in range(bins):
        s = idx == k
        if s.any():
            tot += s.mean() * abs(y[s].mean() - p[s].mean())
    return float(tot)


def calibration_slope_intercept(y, p):
    """Logistic recalibration: logit P(y=1) = a + b * logit(p). Ideal: a = 0, b = 1.
    The intercept is estimated with the slope fixed at 1 (calibration-in-the-large)."""
    lp = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1))
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    slope = float(m.coef_[0, 0])
    # intercept with offset lp (slope fixed at 1): solve by Newton iterations
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp)))
        g, h = np.sum(y - q), np.sum(q * (1 - q)) + 1e-12
        a += g / h
        if abs(g / h) < 1e-8:
            break
    return slope, float(a)


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [(k, int((idx == k).sum()), float(p[idx == k].mean()) if (idx == k).any() else np.nan,
             float(y[idx == k].mean()) if (idx == k).any() else np.nan) for k in range(bins)]


def all_metrics(y, p):
    slope, intercept = calibration_slope_intercept(y, p)
    return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                ece10=ece(y, p, 10), ece5=ece(y, p, 5), ece15=ece(y, p, 15), ece20=ece(y, p, 20),
                ece15m=ece(y, p, 15, mass=True), cal_slope=slope, cal_intercept=intercept)


def shift(context: np.ndarray, query: np.ndarray, ref_tr: np.ndarray) -> dict:
    """Mean per-feature shift of query from context, on train-standardised values (Section 4.8)."""
    mu, sd = np.nanmean(ref_tr, 0), np.nanstd(ref_tr, 0)
    sd[sd == 0] = 1.0
    A, B = (context - mu) / sd, (query - mu) / sd
    w1, lvr, smd = [], [], []
    for j in range(A.shape[1]):
        a, b = A[:, j][np.isfinite(A[:, j])], B[:, j][np.isfinite(B[:, j])]
        if len(a) < 2 or len(b) < 2:
            continue
        w1.append(wasserstein_distance(a, b))
        va, vb = a.var() + 1e-12, b.var() + 1e-12
        lvr.append(abs(np.log(vb / va)))
        smd.append(abs(a.mean() - b.mean()) / np.sqrt(0.5 * (va + vb)))
    return dict(w1=float(np.mean(w1)) if w1 else np.nan, abs_log_vr=float(np.mean(lvr)) if lvr else np.nan,
                smd=float(np.mean(smd)) if smd else np.nan)
