"""Rate-matched missingness generators (as in the paper) plus three new deployment-style patterns.

All logistic generators use slope beta = 1 and a column-specific intercept found by bisection so
that the mean masking probability of a column equals its target (Eq. 2 of the paper). Intercepts
are fitted on the TRAINING rows and the same mechanism is applied to both partitions.
"""
from __future__ import annotations

import numpy as np

BETA = 1.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _intercept(score: np.ndarray, target: float, beta: float = BETA) -> float:
    lo, hi = -50.0, 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(mid + beta * score).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class Mechanism:
    """Fit on training data, then draw masks for any partition (train or test)."""

    def __init__(self, name: str, rate: float, seed: int):
        self.name, self.rate, self.seed = name, rate, seed
        self.rng = np.random.default_rng(seed)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray | None = None):
        self.mu = np.nanmean(X_tr, 0)
        self.sd = np.nanstd(X_tr, 0)
        self.sd[self.sd == 0] = 1.0
        n, d = X_tr.shape
        Z = (X_tr - self.mu) / self.sd
        r = self.rate
        self.cols = np.arange(d)
        if self.name == "MAR":
            k_obs = max(1, int(round(0.25 * d)))
            if d == 1:
                raise ValueError("MAR needs at least two features")
            perm = self.rng.permutation(d)
            self.obs_cols, self.cols = np.sort(perm[:k_obs]), np.sort(perm[k_obs:])
            self.q = min(r * d / len(self.cols), 0.999)
            self.W = self.rng.normal(size=(len(self.obs_cols), len(self.cols)))
            S = Z[:, self.obs_cols] @ self.W
            self.s_mu, self.s_sd = S.mean(0), S.std(0) + 1e-12
            S = (S - self.s_mu) / self.s_sd
            self.a = np.array([_intercept(S[:, j], self.q) for j in range(len(self.cols))])
        elif self.name in ("MNAR", "MNAR2"):
            G = Z if self.name == "MNAR" else np.abs(Z)
            self.a = np.array([_intercept(G[:, j], r) for j in range(d)])
        elif self.name == "MNARY":
            if y_tr is None:
                raise ValueError("MNARY needs labels")
            g = (2 * y_tr - 1).astype(float)          # +1 for positives, -1 for negatives
            self.a = _intercept(g, r)
        elif self.name == "BLOCK":
            n_groups = max(2, d // 4)
            self.groups = np.array_split(self.rng.permutation(d), n_groups)
        elif self.name in ("MCAR", "OUTAGE"):
            pass
        else:
            raise ValueError(self.name)
        return self

    def mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        n, d = X.shape
        Z = (X - self.mu) / self.sd
        U = self.rng.random((n, d))
        M = np.zeros((n, d), dtype=bool)
        r = self.rate
        if self.name == "MCAR":
            M = U < r
        elif self.name == "MAR":
            S = (Z[:, self.obs_cols] @ self.W - self.s_mu) / self.s_sd
            P = _sigmoid(self.a + BETA * S)
            M[:, self.cols] = U[:, self.cols] < P
        elif self.name in ("MNAR", "MNAR2"):
            G = Z if self.name == "MNAR" else np.abs(Z)
            M = U < _sigmoid(self.a + BETA * G)
        elif self.name == "MNARY":
            g = (2 * y - 1).astype(float)[:, None]
            M = U < _sigmoid(self.a + BETA * g)
        elif self.name == "BLOCK":
            # each row loses each feature group (e.g. one instrument or data source) with prob r
            for grp in self.groups:
                rows = self.rng.random(n) < r
                M[np.ix_(rows, grp)] = True
        elif self.name == "OUTAGE":
            # round(r*d) whole columns unavailable for every row of this partition
            k = max(1, int(round(r * d)))
            k = min(k, d - 1)
            M[:, self.rng.choice(d, size=k, replace=False)] = True
        return M


def apply(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    Xm = X.astype(float).copy()
    Xm[M] = np.nan
    return Xm
