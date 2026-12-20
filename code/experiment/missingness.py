"""Missingness generators, extracted verbatim from the Phase 3 runner.

Lifted without modification from Cell 6 of
``notebooks/phase3_runner_AS_RUN.ipynb`` -- the notebook that produced
``data/phase3_results.csv`` -- so the generators can be imported, tested and
read without executing the whole notebook. The only additions are this
docstring, the imports, and the two configuration constants below, which carry
the values recorded in ``data/environment.json`` for the published run.

Nothing else is changed. The functions, their logic and their comments are the
originals; see the notebook for the authoritative record.

The rate matching is the substantive difference from the Phase 2b pilot: each
feature's logistic intercept is solved by bisection so the mean masking
probability equals its target, rather than rescaling probabilities by their
mean and clipping. ``code/analysis/verify_generators.py`` checks that this
holds.
"""

import zlib

import numpy as np

# From data/environment.json -> config, for the published run.
MAR_OBS_FRACTION = 0.25   # share of columns always observed under MAR
BETA = 1.0                # logistic slope of the MAR/MNAR mechanisms

# @title 6. Missingness generators v2 (rate-matched, shared mechanism across partitions)
# Every mechanism is a function of the TRUE (complete) values, standardised with TRAINING statistics,
# built ONCE per (dataset, mechanism, rate, seed) and applied to both partitions. Intercepts are
# calibrated by bisection so the mean masking probability equals its target (no clipping).
# MAR: a fraction MAR_OBS_FRACTION of columns is always observed; each remaining column j is masked
#      with p = sigmoid(a_j + BETA * s_j), s_j = standardised random linear combination of the observed
#      (standardised) columns. Target probability q = rate * d / |targets| so that the REALISED
#      fraction of ALL cells equals `rate` (fix for reviewer point 2).
# MNAR : self-masking, p = sigmoid(a_j + BETA * z_ij)      (high values more likely missing)
# MNAR2: self-masking, p = sigmoid(a_j + BETA * |z_ij|)    (both tails more likely missing)
# The target column is never masked.

def rng_for(*keys):
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in keys])

def _sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))

def _calibrate(score, target):
    lo, hi = -60.0, 60.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(mid + BETA * score).mean() < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def build_spec(mech, Xtr_complete, rate, rng):
    d = Xtr_complete.shape[1]
    mu = Xtr_complete.mean(0); sd = Xtr_complete.std(0); sd[sd < 1e-12] = 1.0
    Z = (Xtr_complete - mu) / sd
    spec = dict(mech=mech, rate=rate, mu=mu, sd=sd)
    if mech == "MAR":
        n_obs = min(max(1, int(round(MAR_OBS_FRACTION * d))), d - 1)
        perm = rng.permutation(d); obs, tgt = np.sort(perm[:n_obs]), np.sort(perm[n_obs:])
        q = rate * d / len(tgt)
        if q > 0.95: raise ValueError(f"MAR infeasible: d={d}, q={q:.2f}; lower MAR_OBS_FRACTION")
        W = rng.normal(size=(n_obs, len(tgt)))
        S = Z[:, obs] @ W; s_mu, s_sd = S.mean(0), S.std(0); s_sd[s_sd < 1e-12] = 1.0
        S = (S - s_mu) / s_sd
        spec.update(obs=obs, tgt=tgt, W=W, s_mu=s_mu, s_sd=s_sd, q=q,
                    a=np.array([_calibrate(S[:, k], q) for k in range(len(tgt))]))
    elif mech in ("MNAR", "MNAR2"):
        score = Z if mech == "MNAR" else np.abs(Z)
        spec["a"] = np.array([_calibrate(score[:, j], rate) for j in range(d)])
    return spec

def mask_probs(X_complete, spec):
    n, d = X_complete.shape
    Z = (X_complete - spec["mu"]) / spec["sd"]
    if spec["mech"] == "MCAR": return np.full((n, d), spec["rate"])
    if spec["mech"] == "MAR":
        P = np.zeros((n, d))
        S = ((Z[:, spec["obs"]] @ spec["W"]) - spec["s_mu"]) / spec["s_sd"]
        P[:, spec["tgt"]] = _sigmoid(spec["a"] + BETA * S); return P
    score = Z if spec["mech"] == "MNAR" else np.abs(Z)
    return _sigmoid(spec["a"] + BETA * score)

def make_mask(X_complete, spec, rng):
    return rng.random(X_complete.shape) < mask_probs(X_complete, spec)

def corrupt(ds, scenario, mech, rate, seed):
    """Returns corrupted train/test matrices + masks. Spec shared across partitions."""
    Xtr, Xte = ds["X"][ds["tr"]], ds["X"][ds["te"]]
    spec = build_spec(mech, Xtr, rate, rng_for(ds["name"], mech, rate, seed, "spec"))
    Mte = make_mask(Xte, spec, rng_for(ds["name"], mech, rate, seed, "test"))
    Mtr = (make_mask(Xtr, spec, rng_for(ds["name"], mech, rate, seed, "train"))
           if scenario == "train_test" else np.zeros_like(Xtr, dtype=bool))
    Xtr_c, Xte_c = Xtr.copy(), Xte.copy(); Xtr_c[Mtr] = np.nan; Xte_c[Mte] = np.nan
    return Xtr_c, Xte_c, Mtr, Mte, spec
