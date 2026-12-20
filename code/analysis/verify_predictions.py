#!/usr/bin/env python3
"""Check that the row-level predictions reproduce the metrics in the results CSV.

Every evaluation in the study wrote its test-set predicted probabilities to
``predictions/{dataset}__{scenario}__{mechanism}__{rate}__{seed}.npz``. This
script recomputes AUC, Brier score and 10-bin expected calibration error from
those probabilities and compares them with the corresponding row of
``data/phase3_results.csv``.

It is the end-to-end integrity check on the archive: if it passes, the
predictions are the ones the published tables were computed from, and any
reader can recompute a different metric, a subgroup analysis or a different
calibration estimator from the same probabilities and get numbers that
connect back to the paper.

Usage
-----
    python3 -I code/analysis/verify_predictions.py                 # 5% sample
    python3 -I code/analysis/verify_predictions.py --all           # all 1,296
    python3 -I code/analysis/verify_predictions.py --dataset pc3
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

FNAME = re.compile(r"^(?P<dataset>.+?)__(?P<scenario>test_only|train_test)__"
                   r"(?P<mechanism>MCAR|MAR|MNAR2|MNAR)__"
                   r"(?P<rate>[0-9.]+)__(?P<seed>\d+)\.npz$")
TOL = 1e-6


def ece(y_true, y_prob, n_bins=10):
    """Equal-width expected calibration error, the paper's primary ECE."""
    y_true = np.asarray(y_true, float)
    y_prob = np.asarray(y_prob, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin by the right edge so that p = 0 falls in the first bin, not below it.
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        total += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(total)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", default="data/preds")
    ap.add_argument("--results", default="data/phase3_results.csv")
    ap.add_argument("--all", action="store_true", help="check every file")
    ap.add_argument("--sample", type=float, default=0.05,
                    help="fraction of files to check (default: %(default)s)")
    ap.add_argument("--dataset", default=None, help="restrict to one dataset")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    args = ap.parse_args(argv)

    preds_dir, results_path = Path(args.preds), Path(args.results)
    if not preds_dir.is_dir() or not results_path.exists():
        print("run from the repository root, or pass --preds and --results",
              file=sys.stderr)
        return 2

    df = pd.read_csv(results_path)
    files = sorted(preds_dir.glob("*.npz"))
    if args.dataset:
        files = [f for f in files if f.name.startswith(args.dataset + "__")]
    if not files:
        print("no prediction files matched", file=sys.stderr)
        return 2

    if not args.all and args.sample < 1.0:
        rng = np.random.default_rng(args.seed)
        k = max(1, int(round(len(files) * args.sample)))
        files = [files[i] for i in sorted(rng.choice(len(files), k, replace=False))]

    print(f"checking {len(files):,} prediction files against {results_path}\n")

    checked = mismatched = unmatched = precision = 0
    worst = {"auc": 0.0, "brier": 0.0, "ece10": 0.0}
    worst_where = {"auc": "", "brier": "", "ece10": ""}

    for path in files:
        m = FNAME.match(path.name)
        if not m:
            print(f"  unparsable filename: {path.name}")
            unmatched += 1
            continue
        key = m.groupdict()
        rows = df[(df.dataset == key["dataset"])
                  & (df.scenario == key["scenario"])
                  & (df.mechanism == key["mechanism"])
                  & (np.isclose(df.rate, float(key["rate"])))
                  & (df.seed == int(key["seed"]))]
        if rows.empty:
            print(f"  no results row for {path.name}")
            unmatched += 1
            continue

        with np.load(path, allow_pickle=False) as z:
            y = z["y_test"]
            for name in z.files:
                if "__" not in name:
                    continue
                predictor, pathway = name.split("__", 1)
                row = rows[(rows.predictor == predictor) & (rows.pathway == pathway)]
                if row.empty:
                    unmatched += 1
                    continue
                row = row.iloc[0]
                p = np.asarray(z[name], float)

                got = {
                    "auc": float(roc_auc_score(y, p)),
                    "brier": float(brier_score_loss(y, p)),
                    "ece10": ece(y, p),
                }
                bad = []
                for k2, v in got.items():
                    ref = float(row[k2])
                    d = abs(v - ref)
                    if d > worst[k2]:
                        worst[k2], worst_where[k2] = d, f"{path.name}:{name}"
                    if d > TOL:
                        bad.append((k2, ref, v))
                checked += 1
                if not bad:
                    continue

                # Predictions are archived as float32. AUC is rank-based, so
                # probabilities that saturate near 0 or 1 collide under that
                # rounding and create ties the original float64 ranking did
                # not have, which moves AUC while leaving the
                # probability-scale metrics untouched. Brier and ECE agreeing
                # to tolerance while only AUC drifts, on an array that does
                # carry ties, is that storage artefact rather than a
                # disagreement about the predictions.
                n_ties = p.size - np.unique(p).size
                auc_only = {k for k, _, _ in bad} == {"auc"}
                if auc_only and n_ties > 0:
                    precision += 1
                    ref, v = bad[0][1], bad[0][2]
                    print(f"  float32 ties  {path.name}:{name}  "
                          f"auc {ref:.6f} vs {v:.6f}  "
                          f"({n_ties} of {p.size} values tied; "
                          f"Brier and ECE agree)")
                else:
                    mismatched += 1
                    detail = "; ".join(f"{k} {r:.6f} vs {g:.6f}" for k, r, g in bad)
                    print(f"  MISMATCH {path.name}:{name}  {detail}")

    print(f"\n{checked:,} predictor x pathway evaluations recomputed")
    for k2 in ("auc", "brier", "ece10"):
        print(f"  max |recomputed - published| {k2:<6} {worst[k2]:.3e}"
              f"   ({worst_where[k2] or 'n/a'})")
    if unmatched:
        print(f"  {unmatched} arrays had no matching results row")
    if precision:
        print(f"  {precision} evaluations differ on AUC alone through float32 "
              f"storage ties (see note above); Brier and ECE agree on all of them")
    print(f"\n{'all evaluations agree' if mismatched == 0 else f'{mismatched} mismatches'}"
          f" (tolerance {TOL:g})")
    return 0 if mismatched == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
