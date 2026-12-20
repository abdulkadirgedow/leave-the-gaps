#!/usr/bin/env python3
"""Check the numeric claims the manuscript makes in prose.

The tables are covered by ``audit_tables.py`` and ``verify_e1_tables.py``. Many claims in
Sections 4 and 5 are not in any table -- rate-stratified effects, per-dataset extremes,
mean AUC levels, degradation slopes, the closed-form shift values -- and those are what
this checks, recomputing each from the released artefacts.

Each check prints the claim as the paper states it, the value recomputed from the data,
and whether they agree.

Usage
-----
    python3 -I code/analysis/audit_prose.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path("data/phase3_results.csv")
TAB = Path("data/tables")
REV9 = Path("data/rev9")
KEY = ["dataset", "scenario", "mechanism", "rate", "seed"]
BRNG = np.random.default_rng(2026)

PASS = FAIL = 0
NOTES = []


def check(claim, paper, got, tol, fmt="{:.4f}"):
    global PASS, FAIL
    if isinstance(paper, (list, tuple)):
        ok = all(abs(p - g) <= tol for p, g in zip(paper, got))
        ps = ", ".join(fmt.format(p) for p in paper)
        gs = ", ".join(fmt.format(g) for g in got)
    else:
        ok = abs(paper - got) <= tol
        ps, gs = fmt.format(paper), fmt.format(got)
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    print(f"  {'ok  ' if ok else 'CHECK'} {claim}")
    print(f"        paper {ps}   data {gs}")
    if not ok:
        NOTES.append(claim)
    return ok


def boot(x, B=10000):
    x = np.asarray(x, float)
    s = x[BRNG.integers(0, len(x), (B, len(x)))].mean(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    if not RES.exists():
        print("run from the repository root", file=sys.stderr)
        return 2
    R = pd.read_csv(RES)
    R["rate"] = R.rate.round(2)
    bi = R[R.config == "tabpfn__builtin"].set_index(KEY).auc
    mn = R[R.config == "tabpfn__mean"].set_index(KEY).auc
    D = (bi - mn).dropna().rename("d").reset_index()

    print("Section 4.2 -- effect by rate\n")
    t5b = pd.read_csv(TAB / "T5b_primary_by_rate.csv")
    t5b["rate"] = t5b.rate.round(2)
    for scen, claims in (("test_only", [(0.1, 0.018, 0.013, 0.024),
                                        (0.3, 0.044, 0.033, 0.055),
                                        (0.5, 0.068, 0.050, 0.087)]),
                         ("train_test", [(0.1, 0.008, 0.004, 0.014),
                                         (0.3, 0.013, 0.007, 0.022)])):
        for rate, m, lo, hi in claims:
            cell = D[(D.scenario == scen) & (np.isclose(D.rate, rate))]
            dl = cell.groupby("dataset").d.mean()
            b = boot(dl.values)
            check(f"{scen} at {int(rate*100)}%: mean and 95% CI",
                  (m, lo, hi), (dl.mean(), b[0], b[1]), 1.1e-3, "{:.3f}")
    cell = D[(D.scenario == "test_only") & (np.isclose(D.rate, 0.5))]
    dl = cell.groupby("dataset").d.mean()
    check("test-only positive on all 18 datasets at 50%", 18, int((dl > 0).sum()), 0, "{:.0f}")

    print("\nSection 4.2 -- rate slope")
    # Additional slope due to test-only corruption, rate as a proportion.
    import statsmodels.formula.api as smf
    sub = D.copy()
    sub["to"] = (sub.scenario == "test_only").astype(int)
    f = smf.mixedlm("d ~ rate * to", sub, groups=sub["dataset"]).fit(reml=True)
    b = f.params["rate:to"]
    ci = f.conf_int().loc["rate:to"]
    check("extra slope from test-only corruption, per unit rate",
          (0.112, 0.097, 0.127), (b, ci[0], ci[1]), 6e-3, "{:.3f}")

    print("\nSection 4.2 -- per-dataset extremes")
    pd_cell = D.groupby(["dataset", "scenario", "mechanism"]).d.mean()
    to = pd_cell.xs("test_only", level="scenario")
    cg = to.loc[("credit-g", "MAR")]
    check("credit-g under MAR, test-only", -0.0015, cg, 5.1e-5)
    neg = pd_cell[pd_cell < 0]
    check("datasets with any negative cell mean", 4, neg.index.get_level_values(0).nunique(),
          0, "{:.0f}")
    kc2 = neg[neg.index.get_level_values(0) == "kc2"]
    check("kc2 negative cells", 3, len(kc2), 0, "{:.0f}")
    check("kc2 largest deficit", -0.0051, kc2.min(), 5.1e-5)
    dia = neg[neg.index.get_level_values(0) == "diabetes"]
    if len(dia):
        check("diabetes negative cell", -0.00002, dia.min(), 5.1e-6, "{:.5f}")

    print("\nSection 4.3 -- mean AUC levels, test-only")
    lv = (R[R.scenario == "test_only"]
          .groupby(["dataset", "config"]).auc.mean()
          .groupby("config").mean())
    for cfg, want in (("tabpfn__builtin", 0.845), ("tabpfn__missforest", 0.828),
                      ("tabpfn__mice", 0.808), ("tabpfn__mean", 0.801)):
        check(f"mean test-only AUC, {cfg}", want, lv[cfg], 5.1e-4, "{:.3f}")

    print("\nSection 4.3 -- the 50% upper-tail MNAR slice")
    sl = R[(R.scenario == "test_only") & (R.mechanism == "MNAR")
           & (np.isclose(R.rate, 0.5))]
    lv2 = sl.groupby(["dataset", "config"]).auc.mean().groupby("config").mean()
    for cfg, want in (("tabpfn__builtin", 0.812), ("tabpfn__missforest", 0.778),
                      ("tabpfn__mice", 0.750), ("tabpfn__mean", 0.747),
                      ("logreg__mice", 0.707)):
        if cfg in lv2.index:
            check(f"AUC at 50% MNAR test-only, {cfg}", want, lv2[cfg], 5.1e-4, "{:.3f}")

    print("\nSection 4.6 -- external indicator columns add nothing in test-only")
    a = R[R.config == "tabpfn__mean"].set_index(KEY).auc
    b2 = R[R.config == "tabpfn__mean+ind"].set_index(KEY).auc
    dd = (b2 - a).dropna().reset_index()
    dto = dd[dd.scenario == "test_only"]
    check("matched comparisons in test-only", 648, len(dto), 0, "{:.0f}")
    check("largest absolute AUC difference", 0.0, float(np.abs(dto[0]).max())
          if 0 in dto.columns else float(np.abs(dto.iloc[:, -1]).max()), 0.0, "{:.1g}")

    print("\nSection 4.9 -- degradation from 10% to 50%, test-only")
    for cfg, want in (("tabpfn__builtin", 0.058), ("tabpfn__missforest", 0.085),
                      ("tabicl__builtin", 0.104), ("tabpfn__mean", 0.108)):
        g = R[(R.scenario == "test_only") & (R.config == cfg)]
        lo = g[np.isclose(g.rate, 0.1)].groupby("dataset").auc.mean().mean()
        hi = g[np.isclose(g.rate, 0.5)].groupby("dataset").auc.mean().mean()
        check(f"AUC fall 10%->50%, {cfg}", want, lo - hi, 5.1e-4, "{:.3f}")

    print("\nSection 4.8 -- closed-form shift under MCAR")
    for r, want in ((0.1, 0.105), (0.3, 0.357), (0.5, 0.693)):
        check(f"|log VR| = -log(1-r) at r={r}", want, -np.log(1 - r), 5.1e-4, "{:.3f}")

    print("\nSection 5 -- dataset size range")
    man = pd.read_csv(TAB / "dataset_manifest.csv")
    check("smallest and largest dataset", (522, 5404),
          (man.n_rows.min(), man.n_rows.max()), 0, "{:.0f}")
    # The manuscript states a 34% threshold: at 35% the count would be 13, because
    # diabetes sits at 34.9%.
    sub = man[man.positive_rate < 0.34]
    check("datasets with positive rate below 34%", 12, len(sub), 0, "{:.0f}")
    check("positive-rate range among those, %", (5, 34),
          (100 * sub.positive_rate.min(), 100 * sub.positive_rate.max()), 0.55, "{:.0f}")

    print("\nSection 4.7 -- E1 indicator effect by rate, test-only")
    e1 = pd.concat([pd.read_csv(f) for f in
                    glob.glob(str(REV9 / "results" / "E1_shard*of*.csv"))])
    w = e1.pivot_table(index=["dataset", "split_seed", "scenario", "mechanism",
                              "rate", "mask_seed"],
                       columns="arm", values="auc").dropna(
                           subset=["builtin", "ko", "mean"]).reset_index()
    w["ind"] = w.builtin - w.ko
    for rate, m, lo, hi in ((0.1, 0.016, 0.012, 0.021), (0.3, 0.039, 0.028, 0.050),
                            (0.5, 0.056, 0.042, 0.071)):
        g = w[(w.scenario == "to") & (np.isclose(w.rate, rate))]
        dl = g.groupby("dataset")["ind"].mean()
        b = boot(dl.values)
        check(f"indicator effect at {int(rate*100)}%, test-only",
              (m, lo, hi), (dl.mean(), b[0], b[1]), 1.1e-3, "{:.3f}")

    print("\nSection 4.7 -- E1 arm levels, test-only")
    lv3 = (e1[e1.scenario == "to"].groupby(["dataset", "arm"]).auc.mean()
           .groupby("arm").mean())
    for arm, want in (("builtin", 0.848), ("ko", 0.811), ("mean", 0.805)):
        check(f"mean test-only AUC, E1 {arm}", want, lv3[arm], 5.1e-4, "{:.3f}")

    print("\nSection 4.7 -- replication in TabPFN-2.5")
    e3 = pd.concat([pd.read_csv(f) for f in
                    glob.glob(str(REV9 / "results" / "E3a_shard*of*.csv"))])
    w3 = e3.pivot_table(index=["dataset", "split_seed", "scenario", "mechanism",
                               "rate", "mask_seed"],
                        columns="arm", values="auc").dropna(
                            subset=["builtin", "ko", "mean"]).reset_index()
    w3["total"] = w3.builtin - w3["mean"]
    w3["ind"] = w3.builtin - w3.ko
    for scen, tm, tlo, thi in (("to", 0.036, 0.027, 0.045), ("tt", 0.006, 0.004, 0.009)):
        dl = w3[w3.scenario == scen].groupby("dataset").total.mean()
        b = boot(dl.values)
        check(f"E3a total, {scen}", (tm, tlo, thi), (dl.mean(), b[0], b[1]),
              1.1e-3, "{:.3f}")
    dl = w3[w3.scenario == "to"].groupby("dataset")["ind"].mean()
    b = boot(dl.values)
    check("E3a indicator, test-only", (0.033, 0.026, 0.041),
          (dl.mean(), b[0], b[1]), 1.1e-3, "{:.3f}")
    dlt = w3[w3.scenario == "to"].groupby("dataset").total.mean()
    check("E3a indicator share, test-only, %", 92,
          100 * dl.mean() / dlt.mean(), 0.51, "{:.0f}")

    print("\nSection 4.10 -- E6 mean test-only AUC")
    e6 = pd.concat([pd.read_csv(f) for f in
                    glob.glob(str(REV9 / "results" / "E6_shard*of*.csv"))])
    lv4 = e6.groupby(["dataset", "arm"]).auc.mean().groupby("arm").mean()
    for arm, want in (("xgb_native_aug", 0.808), ("xgb_mean", 0.768),
                      ("xgb_native", 0.747)):
        if arm in lv4.index:
            check(f"mean test-only AUC, E6 {arm}", want, lv4[arm], 5.1e-4, "{:.3f}")

    print(f"\n{PASS} claims agree, {FAIL} to look at")
    if NOTES:
        print("\nto look at:")
        for n in NOTES:
            print(f"  - {n}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
