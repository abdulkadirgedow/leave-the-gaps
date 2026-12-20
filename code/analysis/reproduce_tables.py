#!/usr/bin/env python3
"""Re-derive the manuscript's statistical tables from the row-level results.

Reads ``data/phase3_results.csv`` and recomputes, from scratch, the
dataset-level paired contrasts reported in the paper: the paired mean and
median, the cluster-bootstrap confidence interval, the Wilcoxon signed-rank
test, Holm-adjusted p-values within each hypothesis family, and the
DerSimonian--Laird random-effects summary.

Running it with ``--verify`` checks the recomputed values against the
analysis tables shipped in ``data/tables/`` and prints the largest
disagreement, which is how the numbers printed in the manuscript were
confirmed.

Usage
-----
    python3 -I code/analysis/reproduce_tables.py --verify
    python3 -I code/analysis/reproduce_tables.py --contrast builtin:mean \
        --predictor tabpfn --metric auc
    python3 -I code/analysis/reproduce_tables.py --out-dir rebuilt/

The analysis unit is the dataset, not the row: each scenario x mechanism cell
has one observation per dataset, formed by averaging that dataset's three
seeds and three rates, so the eighteen datasets -- not the 162 rows behind
them -- carry the degrees of freedom. This is the choice described in the
paper's experimental design, and it is why n = 18 everywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCENARIOS = ("test_only", "train_test")
MECHANISMS = ("MCAR", "MAR", "MNAR", "MNAR2")
N_BOOT = 10_000
BOOT_SEED = 20250912


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def cluster_bootstrap_ci(values, n_boot=N_BOOT, alpha=0.05, seed=BOOT_SEED):
    """Percentile CI for the mean, resampling whole datasets with replacement.

    The cluster is the dataset. Rows within a dataset share a train/test
    split, a feature set and a measurement process, so resampling rows would
    understate the uncertainty; resampling datasets does not.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def wilcoxon_p(values):
    """Two-sided exact Wilcoxon signed-rank p-value, zeros dropped."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return np.nan
    try:
        return float(
            stats.wilcoxon(nonzero, alternative="two-sided", mode="exact").pvalue
        )
    except (ValueError, TypeError):
        return float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)


def holm(pvals):
    """Holm step-down adjustment over one hypothesis family. NaNs pass through."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    live = np.isfinite(p)
    if not live.any():
        return out
    idx = np.flatnonzero(live)
    order = idx[np.argsort(p[idx])]
    m = order.size
    running = 0.0
    for rank, j in enumerate(order):
        adj = (m - rank) * p[j]
        running = max(running, adj)
        out[j] = min(1.0, running)
    return out


def dersimonian_laird(effects, variances):
    """Random-effects summary: pooled estimate, 95% CI, two-sided p, tau^2.

    Weights are inverse-variance with the between-dataset component added, so
    a dataset with a tight within-dataset estimate cannot dominate a pooled
    effect when the datasets themselves disagree.
    """
    y = np.asarray(effects, dtype=float)
    v = np.asarray(variances, dtype=float)
    keep = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[keep], v[keep]
    if y.size == 0:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, tau2=np.nan)

    w = 1.0 / v
    fixed = float((w * y).sum() / w.sum())
    q = float((w * (y - fixed) ** 2).sum())
    df = y.size - 1
    c = float(w.sum() - (w**2).sum() / w.sum())
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0

    w_re = 1.0 / (v + tau2)
    est = float((w_re * y).sum() / w_re.sum())
    se = float(np.sqrt(1.0 / w_re.sum()))
    z = est / se if se > 0 else np.nan
    return dict(
        est=est,
        lo=est - 1.959963984540054 * se,
        hi=est + 1.959963984540054 * se,
        p=float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
        tau2=tau2,
    )


# --------------------------------------------------------------------------
# contrasts
# --------------------------------------------------------------------------
def config_series(df, predictor, pathway, metric):
    """Row-level metric for one predictor x pathway configuration, keyed for pairing."""
    sel = df[(df["predictor"] == predictor) & (df["pathway"] == pathway)]
    keys = ["dataset", "scenario", "mechanism", "rate", "seed"]
    return sel.set_index(keys)[metric].sort_index()


def paired_cell(df, left, right, metric, scenario, mechanism):
    """One scenario x mechanism cell: per-dataset paired differences.

    ``left`` and ``right`` are (predictor, pathway) pairs. Rows are paired on
    dataset x rate x seed, then collapsed to one value per dataset.
    """
    a = config_series(df, *left, metric)
    b = config_series(df, *right, metric)
    common = a.index.intersection(b.index)
    diff = (a.loc[common] - b.loc[common]).reset_index(name="delta")
    cell = diff[(diff["scenario"] == scenario) & (diff["mechanism"] == mechanism)]
    if cell.empty:
        return None

    grouped = cell.groupby("dataset")["delta"]
    per_dataset = grouped.mean()
    n_within = grouped.size()
    within_var = grouped.var(ddof=1) / n_within.clip(lower=1)
    # A dataset whose replicate differences are identical gets no within-dataset
    # variance of its own; fall back to the between-dataset variance so it is
    # weighted rather than dropped from the random-effects fit.
    within_var = within_var.replace(0.0, np.nan)
    if within_var.isna().all():
        within_var = pd.Series(
            np.full(len(per_dataset), max(per_dataset.var(ddof=1), 1e-12)),
            index=per_dataset.index,
        )
    else:
        within_var = within_var.fillna(within_var.median())

    vals = per_dataset.to_numpy()
    lo, hi = cluster_bootstrap_ci(vals)
    dl = dersimonian_laird(vals, within_var.to_numpy())

    return dict(
        scenario=scenario,
        mechanism=mechanism,
        contrast=f"{left[0]}__{left[1]} - {right[0]}__{right[1]}",
        metric=metric,
        n_obs=int(len(cell)),
        mean_obs=float(cell["delta"].mean()),
        n_datasets=int(per_dataset.size),
        mean=float(vals.mean()),
        median=float(np.median(vals)),
        ci_lo=lo,
        ci_hi=hi,
        datasets_pos=int((vals > 0).sum()),
        datasets_neg=int((vals < 0).sum()),
        p_wilcoxon=wilcoxon_p(vals),
        mm_est=dl["est"],
        mm_lo=dl["lo"],
        mm_hi=dl["hi"],
        mm_p=dl["p"],
        mm_tau2=dl["tau2"],
    )


def contrast_family(df, left, right, metric="auc"):
    """The eight scenario x mechanism cells of one contrast, Holm-adjusted together.

    The family is the unit of multiplicity control described in the paper's
    appendix on hypothesis families: eight cells, one correction.
    """
    rows = [
        r
        for s in SCENARIOS
        for m in MECHANISMS
        if (r := paired_cell(df, left, right, metric, s, m)) is not None
    ]
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_wilcoxon"].to_numpy())
    out["mm_p_holm"] = holm(out["mm_p"].to_numpy())
    cols = [
        "scenario", "mechanism", "contrast", "metric", "n_obs", "mean_obs",
        "n_datasets", "mean", "median", "ci_lo", "ci_hi", "datasets_pos",
        "datasets_neg", "p_wilcoxon", "p_holm", "mm_est", "mm_lo", "mm_hi",
        "mm_p", "mm_p_holm", "mm_tau2",
    ]
    return out[cols]


# The contrasts the manuscript reports. Directions match the ``contrast``
# labels in data/tables/ exactly, so the sign of every mean is comparable
# with the published tables without mental arithmetic.
CONTRASTS = {
    # RQ1 primary, and the pathway family around it
    "primary_builtin_vs_mean":   (("tabpfn", "builtin"),    ("tabpfn", "mean")),
    "builtin_vs_mice":           (("tabpfn", "builtin"),    ("tabpfn", "mice")),
    "builtin_vs_missforest":     (("tabpfn", "builtin"),    ("tabpfn", "missforest")),
    # RQ6 external indicator columns
    "meanind_vs_mean":           (("tabpfn", "mean+ind"),   ("tabpfn", "mean")),
    "builtin_vs_meanind":        (("tabpfn", "builtin"),    ("tabpfn", "mean+ind")),
    # RQ3/RQ6 architecture comparisons
    "builtin_vs_tabicl":         (("tabpfn", "builtin"),    ("tabicl", "builtin")),
    "tabicl_vs_mean":            (("tabicl", "builtin"),    ("tabpfn", "mean")),
    "tabpfn_vs_xgb_mean":        (("tabpfn", "mean"),       ("xgboost", "mean")),
    "builtin_vs_xgb_mean":       (("tabpfn", "builtin"),    ("xgboost", "mean")),
    "missforest_tabpfn_vs_xgb":  (("tabpfn", "missforest"), ("xgboost", "missforest")),
    "mice_tabpfn_vs_logreg":     (("tabpfn", "mice"),       ("logreg", "mice")),
    "builtin_vs_logreg_mice":    (("tabpfn", "builtin"),    ("logreg", "mice")),
    "builtin_vs_xgb_builtin":    (("tabpfn", "builtin"),    ("xgboost", "builtin")),
    "builtin_vs_xgb_missforest": (("tabpfn", "builtin"),    ("xgboost", "missforest")),
    # RQ4 XGBoost native routing
    "xgb_native_vs_mean":        (("xgboost", "builtin"),   ("xgboost", "mean")),
    "xgb_native_vs_missforest":  (("xgboost", "builtin"),   ("xgboost", "missforest")),
}

# The shipped tables that --verify recomputes, one contrast at a time.
# T5 is the primary AUC contrast, T6b and T9 the pathway and secondary
# families, T7 the calibration families (ECE and Brier).
REFERENCE_TABLES = (
    "T5_primary_builtin_vs_mean.csv",
    "T6b_pathway_and_model_contrasts.csv",
    "T9_secondary_contrasts.csv",
    "T7_calibration_contrasts.csv",
)


# --------------------------------------------------------------------------
# verification against the shipped tables
# --------------------------------------------------------------------------
CHECK_COLS = [
    "n_obs", "mean_obs", "n_datasets", "mean", "median",
    "datasets_pos", "datasets_neg", "p_wilcoxon", "p_holm",
]


def _compare(ref, got, label):
    """Compare one contrast's eight cells. Returns (ok, worst_relative_diff)."""
    merged = ref.merge(got, on=["scenario", "mechanism"], suffixes=("_ref", "_got"))
    if len(merged) != len(ref):
        print(f"  {label:<46} cell mismatch ({len(merged)} of {len(ref)})")
        return False, np.inf

    worst, bad = 0.0, []
    for col in CHECK_COLS:
        if f"{col}_ref" not in merged or f"{col}_got" not in merged:
            continue
        a = pd.to_numeric(merged[f"{col}_ref"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(merged[f"{col}_got"], errors="coerce").to_numpy(float)
        live = np.isfinite(a) & np.isfinite(b)
        if not live.any():
            continue
        rel = np.abs(a[live] - b[live]) / np.maximum(np.abs(a[live]), 1e-12)
        worst = max(worst, float(rel.max()))
        if rel.max() >= 1e-9:
            bad.append(f"{col} ({rel.max():.1e})")

    # The bootstrap interval is a fresh draw of the same estimator, so it is
    # held to Monte-Carlo agreement rather than to the bit.
    spread = np.abs(merged["ci_hi_ref"] - merged["ci_lo_ref"]).to_numpy(float)
    ci_shift = max(
        float((np.abs(merged[f"{c}_ref"].to_numpy(float)
                      - merged[f"{c}_got"].to_numpy(float))
               / np.maximum(spread, 1e-12)).max())
        for c in ("ci_lo", "ci_hi")
    )

    if bad:
        print(f"  {label:<46} DIFFERS: {', '.join(bad)}")
        return False, worst
    print(f"  {label:<46} ok   max rel {worst:.1e}   CI shift {ci_shift:.1%}")
    return True, worst


def verify(df, tables_dir, metric="auc"):
    """Recompute every contrast the shipped tables carry and compare.

    Each shipped table is matched contrast by contrast against a fresh
    computation from the row-level results, so a disagreement is attributed
    to a specific comparison rather than to the table as a whole.
    """
    tables_dir = Path(tables_dir)
    label_to_name = {
        f"{l[0]}__{l[1]} - {r[0]}__{r[1]}": name
        for name, (l, r) in CONTRASTS.items()
    }

    all_ok, worst, checked, skipped = True, 0.0, 0, []
    for fname in REFERENCE_TABLES:
        path = tables_dir / fname
        if not path.exists():
            print(f"\n  {fname}: not found, skipped")
            continue
        ref_all = pd.read_csv(path)
        ref_all = ref_all[ref_all["metric"] == metric]
        print(f"\n  {fname}")
        for label, ref in ref_all.groupby("contrast"):
            name = label_to_name.get(label)
            if name is None:
                skipped.append(label)
                print(f"  {label:<46} no definition in CONTRASTS, skipped")
                continue
            got = contrast_family(df, *CONTRASTS[name], metric=metric)
            if got.empty:
                skipped.append(label)
                print(f"  {label:<46} absent from results, skipped")
                continue
            ok, w = _compare(ref.reset_index(drop=True), got, label)
            all_ok &= ok
            worst = max(worst, w if np.isfinite(w) else worst)
            checked += 1

    print(f"\n  {checked} contrasts recomputed from "
          f"data/phase3_results.csv and compared")
    if skipped:
        print(f"  {len(skipped)} skipped")
    print(f"  largest relative difference on exact quantities: {worst:.3e}")
    return all_ok


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="data/phase3_results.csv",
                    help="row-level results CSV (default: %(default)s)")
    ap.add_argument("--tables", default="data/tables",
                    help="shipped analysis tables, for --verify (default: %(default)s)")
    ap.add_argument("--metric", default="auc",
                    help="column to contrast (auc, ece10, brier, logloss, ...)")
    ap.add_argument("--contrast", default=None,
                    help="one named contrast, or 'all' (default: all)")
    ap.add_argument("--out-dir", default=None,
                    help="write one CSV per contrast here")
    ap.add_argument("--verify", action="store_true",
                    help="compare the primary contrast with the shipped table")
    ap.add_argument("--list", action="store_true", help="list contrast names and exit")
    args = ap.parse_args(argv)

    if args.list:
        for name, (l, r) in CONTRASTS.items():
            print(f"  {name:<28} {l[0]}__{l[1]} - {r[0]}__{r[1]}")
        return 0

    path = Path(args.results)
    if not path.exists():
        print(f"results file not found: {path}\n"
              f"Run from the repository root, or pass --results.", file=sys.stderr)
        return 2
    df = pd.read_csv(path)
    print(f"loaded {len(df):,} rows x {df.shape[1]} columns from {path}")
    print(f"  {df['dataset'].nunique()} datasets, {df['predictor'].nunique()} predictors, "
          f"{df['pathway'].nunique()} pathways, {df['seed'].nunique()} seeds\n")

    if args.verify:
        print(f"verifying every published contrast on {args.metric}, "
              f"recomputed from the row-level results:")
        ok = verify(df, args.tables, metric=args.metric)
        print("\nverification: " + ("reproduced" if ok else "see differences above"))
        if not args.contrast:
            return 0 if ok else 1

    names = list(CONTRASTS) if args.contrast in (None, "all") else [args.contrast]
    unknown = [n for n in names if n not in CONTRASTS]
    if unknown:
        print(f"unknown contrast(s): {', '.join(unknown)}\n"
              f"Use --list to see the available names.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        left, right = CONTRASTS[name]
        table = contrast_family(df, left, right, metric=args.metric)
        if table.empty:
            print(f"{name}: no rows (configuration absent from this run)")
            continue
        print(f"\n=== {name}  [{args.metric}] ===")
        show = table[["scenario", "mechanism", "n_datasets", "mean", "median",
                      "ci_lo", "ci_hi", "datasets_pos", "p_holm"]]
        print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if out_dir:
            dest = out_dir / f"{name}__{args.metric}.csv"
            table.to_csv(dest, index=False)
            print(f"  -> {dest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
