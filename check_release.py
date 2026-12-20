#!/usr/bin/env python3
"""Check that this repository holds every artefact the paper says it holds.

Appendix E of the paper maps each table, figure and quantitative claim to the file that
produces it. This script reads that list — reproduced below so the check does not depend
on having the LaTeX source — and reports anything missing.

Run it before publishing the repository or minting an archive DOI:

    python3 check_release.py

Exit status is 0 only when nothing is missing. The two prediction directories are large
and are the usual omission, so they are reported separately with their expected counts.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: Every path named in Appendix E, relative to data/. The paper writes them without the
#: data/ prefix because data/ is the archive root.
APPENDIX_E = [
    "tables/T4_xgboost_default_direction.csv",
    "tables/T3_realised_missingness.csv",
    "tables/realised_missingness_detail.csv",
    "tables/dataset_manifest.csv",
    "tables/dataset_excluded.csv",
    "tables/T5_primary_builtin_vs_mean.csv",
    "tables/T6_factorial_means.csv",
    "tables/T8_shift_vs_penalty.csv",
    "tables/T10_per_dataset_primary.csv",
    "tables/T7b_ece_bin_sensitivity.csv",
    "tables/T5b_primary_by_rate.csv",
    "tables/T6b_pathway_and_model_contrasts.csv",
    "tables/T9_secondary_contrasts.csv",
    "tables/T7_calibration_contrasts.csv",
    "phase3_results.csv",
    "environment.json",
    "implementation_diagnostics.json",
    "rev9/analysis_out/E1_decomposition.csv",
    "rev9/analysis_out/E1_total_by_cell.csv",
    "rev9/analysis_out/E1_split_sensitivity.csv",
    "rev9/analysis_out/E3a_contrasts.csv",
    "rev9/analysis_out/E6_contrasts.csv",
    "rev9/analysis_out/E5_decomposition.csv",
    "rev9/results_natural/E5_natural.csv",
    "rev9/results_natural/E5_dataset_summary.csv",
]

#: Groups named by wildcard in Appendix E, with the number of files expected.
GLOBS = [
    ("rev9/analysis_out", "E1_heterogeneity_*.csv", 2),
    ("rev9/analysis_out", "E1_influence_*.csv", 2),
    ("rev9/analysis_out", "E1_cal_slope_*.csv", 2),
    ("rev9/analysis_out", "E1_cal_intercept_*.csv", 2),
    ("rev9/results", "E*_shard*.csv", 6),
    ("splits", "*.npz", 18),
]

#: The large prediction sets, reported separately.
PREDS = [
    ("preds", 1296, "row-level predictions, original run (12,960 evaluations)"),
    ("rev9/results/preds", 8424, "row-level predictions, E1/E3a/E6 (25,272 evaluations)"),
]

#: Code the Code availability statement names.
#: The original run and the revision use two different generator implementations, which
#: Section 3.7 describes ("re-implemented for these experiments"). Both must be present.
CODE = [
    "code/experiment/missingness.py",            # original run's generators
    "code/experiment/rev9/missingness.py",       # revision's re-implementation
    "code/experiment/rev9/imputers.py",
    "code/experiment/rev9/indicator_ablation.py",
    "code/experiment/rev9/run.py",
    "code/experiment/rev9/run_natural.py",
    "code/experiment/rev9/analysis.py",
    "code/analysis/reproduce_tables.py",
    "code/analysis/make_e5_table.py",
]


def main() -> int:
    data = ROOT / "data"
    missing, thin = [], []

    print("Appendix E artefacts")
    for rel in APPENDIX_E:
        p = data / rel
        ok = p.exists()
        if not ok:
            missing.append(f"data/{rel}")
        print(f"  {'ok  ' if ok else 'MISS'} data/{rel}")

    print("\nFile groups")
    for sub, pat, n in GLOBS:
        got = len(list((data / sub).glob(pat))) if (data / sub).is_dir() else 0
        ok = got >= n
        if not ok:
            thin.append(f"data/{sub}/{pat}: {got} of {n}")
        print(f"  {'ok  ' if ok else 'THIN'} data/{sub}/{pat:26s} {got:>5} of {n}")

    print("\nCode named by the Code availability statement")
    for rel in CODE:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        print(f"  {'ok  ' if p.exists() else 'MISS'} {rel}")

    print("\nPrediction archives (large; often omitted from a working copy)")
    preds_missing = []
    for sub, n, what in PREDS:
        d = data / sub
        got = len(list(d.glob("*.npz"))) if d.is_dir() else 0
        ok = got == n
        if not ok:
            preds_missing.append(f"data/{sub}: {got} of {n} .npz — {what}")
        print(f"  {'ok  ' if ok else 'MISS'} data/{sub:22s} {got:>5} of {n:>5}  {what}")

    print("\n" + "-" * 72)
    if not (missing or thin or preds_missing):
        print("Complete: every artefact the paper names is present.")
        return 0
    for m in missing + thin:
        print(f"  MISSING  {m}")
    for m in preds_missing:
        print(f"  MISSING  {m}")
    print("\nThe repository does not yet match what the paper promises. Add the files")
    print("above before publishing it or minting an archive DOI.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
