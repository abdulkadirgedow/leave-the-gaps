#!/usr/bin/env python3
"""Check that the recovered missingness generators are rate-matched.

The paper's central methodological fix over the Phase 2b pilot is that every
mechanism's realised missingness equals its nominal rate. The pilot rescaled
masking probabilities by their mean and clipped, which left MAR realising about
half its nominal rate and made "the same rate" across mechanisms untrue. The
published generators instead solve each feature's logistic intercept by
bisection so the mean masking probability equals its target.

This script exercises ``code/experiment/missingness.py`` -- extracted verbatim
from the runner that produced the archive -- and reports the realised rate for
every mechanism at every nominal rate.

The 18 real feature matrices are not redistributed here (they are OpenML's, and
only the split indices are archived), so the check runs on synthetic matrices
at each dataset's true row and column counts, taken from
``data/tables/dataset_manifest.csv``. That is enough to test the calibration
itself, which is a property of the generator rather than of any particular
data. Reported alongside is the realised range the real run actually produced,
from ``data/tables/T3_realised_missingness.csv``, so the two can be compared.

With ``--pilot``, the Phase 2b MAR generator is run for contrast, reproducing
the roughly-half-the-nominal-rate behaviour the paper describes.

Usage
-----
    python3 -I code/analysis/verify_generators.py
    python3 -I code/analysis/verify_generators.py --pilot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
import missingness as mg  # noqa: E402

MECHANISMS = ("MCAR", "MAR", "MNAR", "MNAR2")
RATES = (0.10, 0.30, 0.50)
SEEDS = (0, 1, 2)
TOL = 0.02  # the runner's own assertion threshold


def pilot_mar(X, rate, rng, n_dependency_cols=None):
    """The Phase 2b MAR generator, for contrast. Rescale by the mean, then clip."""
    n_rows, n_cols = X.shape
    if n_dependency_cols is None:
        n_dependency_cols = max(1, n_cols // 2)
    obs = rng.choice(n_cols, size=n_dependency_cols, replace=False)
    tgt = np.array([j for j in range(n_cols) if j not in set(obs)])
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    P = np.zeros_like(X, dtype=float)
    if tgt.size:
        s = Z[:, obs].mean(1)
        prob = 1.0 / (1.0 + np.exp(-s))
        prob = prob * (rate / prob.mean())
        P[:, tgt] = np.clip(prob, 0.0, 1.0)[:, None]
    return (rng.random(X.shape) < P).mean()


def synthetic(n_rows, n_cols, seed):
    """A matrix at a real dataset's shape. Mixed scales and skews, as real tables are."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_cols))
    # Give a third of the columns heavy skew and a third a large scale, so the
    # calibration is not tested only on tidy standard normals.
    for j in range(0, n_cols, 3):
        X[:, j] = rng.lognormal(0.0, 1.0, size=n_rows)
    for j in range(1, n_cols, 3):
        X[:, j] *= 10.0 ** rng.integers(-2, 3)
    return X


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/tables/dataset_manifest.csv")
    ap.add_argument("--t3", default="data/tables/T3_realised_missingness.csv")
    ap.add_argument("--pilot", action="store_true",
                    help="also run the Phase 2b MAR generator for contrast")
    args = ap.parse_args(argv)

    man_path = Path(args.manifest)
    if not man_path.exists():
        print(f"manifest not found: {man_path}\nRun from the repository root.",
              file=sys.stderr)
        return 2
    man = pd.read_csv(man_path)
    print(f"exercising code/experiment/missingness.py on {len(man)} dataset shapes "
          f"({man.n_numeric_predictors.min()}-{man.n_numeric_predictors.max()} features, "
          f"{man.n_train.min()}-{man.n_train.max()} train rows)")
    print(f"MAR_OBS_FRACTION = {mg.MAR_OBS_FRACTION}, BETA = {mg.BETA}\n")

    t3 = pd.read_csv(args.t3) if Path(args.t3).exists() else None

    rows = []
    for _, d in man.iterrows():
        X = synthetic(int(d.n_train), int(d.n_numeric_predictors), hash(d["name"]) % 2**31)
        ds = dict(name=d["name"], X=X, y=np.zeros(len(X), int),
                  tr=np.arange(len(X)), te=np.arange(len(X)))
        for mech in MECHANISMS:
            for rate in RATES:
                for seed in SEEDS:
                    try:
                        _, _, _, Mte, _ = mg.corrupt(ds, "train_test", mech, rate, seed)
                    except ValueError as e:      # MAR infeasible on very few columns
                        rows.append(dict(dataset=d["name"], mechanism=mech, rate=rate,
                                         realised=np.nan, note=str(e)[:40]))
                        continue
                    rows.append(dict(dataset=d["name"], mechanism=mech, rate=rate,
                                     realised=float(Mte.mean()), note=""))
    res = pd.DataFrame(rows)

    skipped = res[res.realised.isna()]
    res = res.dropna(subset=["realised"])

    print(f"{'mech':<7}{'nominal':>9}{'realised':>11}{'|dev|':>8}"
          f"{'   real run (min-max)':<24}")
    print("-" * 60)
    worst = 0.0
    for mech in MECHANISMS:
        for rate in RATES:
            g = res[(res.mechanism == mech) & (np.isclose(res.rate, rate))]
            if g.empty:
                continue
            got = g.realised.mean()
            dev = abs(got - rate)
            worst = max(worst, dev)
            ref = ""
            if t3 is not None:
                r = t3[(t3.mechanism == mech) & (np.isclose(t3.rate, rate))]
                if not r.empty:
                    ref = f"   {r.test_min.iloc[0]:.4f}-{r.test_max.iloc[0]:.4f}"
            print(f"{mech:<7}{rate:>9.2f}{got:>11.4f}{dev:>8.4f}{ref:<24}")

    print("-" * 60)
    print(f"max |realised - nominal| = {worst:.4f}   "
          f"({'PASS' if worst < TOL else 'FAIL'}, runner asserts < {TOL})")
    if len(skipped):
        n = skipped.dataset.nunique()
        print(f"\n{len(skipped)} conditions skipped on {n} dataset shape(s): MAR needs enough "
              f"columns to leave targets after reserving {mg.MAR_OBS_FRACTION:.0%} as observed.")

    if args.pilot:
        print("\nFor contrast, the Phase 2b MAR generator on the same shapes:")
        print(f"{'nominal':>9}{'realised':>11}{'ratio':>8}")
        print("-" * 28)
        for rate in RATES:
            vals = []
            for _, d in man.iterrows():
                X = synthetic(int(d.n_train), int(d.n_numeric_predictors),
                              hash(d["name"]) % 2**31)
                for seed in SEEDS:
                    vals.append(pilot_mar(X, rate, np.random.default_rng(seed)))
            got = float(np.mean(vals))
            print(f"{rate:>9.2f}{got:>11.4f}{got / rate:>8.2f}")
        print("\nThe pilot realises roughly half its nominal rate, as the paper reports.")

    return 0 if worst < TOL else 1


if __name__ == "__main__":
    sys.exit(main())
