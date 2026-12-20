#!/usr/bin/env python3
"""Audit every remaining manuscript table against its source artefact.

Tables 4.3, D.1 and D.2 are covered by ``verify_e1_tables.py``. This covers the rest:
3.1 (XGBoost audit), 3.2 (realised rates), 3.3 (datasets), 4.1 (primary contrast),
4.2 (predictor x pathway grid), 4.4 (shift association), A.1 (per-dataset), B.1 (ECE
binning) and C.1 (compute).

Values are parsed out of ``paper/tables/*.tex`` so the comparison is against what the
manuscript prints, not a transcription of it.

Usage
-----
    python3 -I code/analysis/audit_tables.py
    python3 -I code/analysis/audit_tables.py --table 4.1
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PAPER = Path("paper/tables")
TAB = Path("data/tables")
RES = Path("data/phase3_results.csv")
REV9 = Path("data/rev9")

MECHS = ("MCAR", "MAR", "MNAR", "MNAR2")

# The manuscript abbreviates three dataset names to fit the column width.
ALIAS = {
    "blood-transfusion": "blood-transfusion-service-center",
    "climate-model-crashes": "climate-model-simulation-crashes",
    "banknote-auth.": "banknote-authentication",
}


def dataset_name(cell):
    n = re.sub(r"\\[a-zA-Z]+|[{}]", "", cell).strip()
    return ALIAS.get(n, n)
KEY = ["dataset", "scenario", "mechanism", "rate", "seed"]


# --------------------------------------------------------------------------
def cells(name):
    """Data rows of a booktabs table, as lists of cell strings."""
    text = (PAPER / name).read_text()
    body = text.split(r"\midrule", 1)[-1].split(r"\bottomrule")[0]
    out = []
    for line in body.split(r"\\"):
        line = line.replace(r"\addlinespace", "").strip()
        if not line or line.startswith(("%", r"\cmidrule")):
            continue
        row = [c.strip() for c in line.split("&")]
        if len(row) > 1:
            out.append(row)
    return out


def nums(s):
    """Every number in a cell, with LaTeX minus signs and en-dash ranges handled."""
    s = (s.replace("$-$", "-").replace("−", "-").replace("$", "")
          .replace("--", " ").replace("{", "").replace("}", "")
          .replace(r"\,", "").replace(r"\%", "").replace("%", "")
          .replace(r"\times10^", "e").replace("^", ""))
    s = re.sub(r"(?<=\d),(?=\d\d\d\b)", "", s)   # thousands separators
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", s)]


def one(s):
    v = nums(s)
    return v[0] if v else np.nan


class Audit:
    def __init__(self, title):
        self.title = title
        self.n = self.bad = 0
        self.worst = 0.0
        self.msgs = []

    def eq(self, label, paper, got, tol):
        self.n += 1
        if (isinstance(paper, float) and np.isnan(paper)) and \
           (isinstance(got, float) and np.isnan(got)):
            return
        d = abs(paper - got)
        self.worst = max(self.worst, d)
        if d > tol:
            self.bad += 1
            self.msgs.append(f"    {label:<48}paper {paper:<12.5g}data {got:<12.5g}"
                             f"diff {d:.3g}")

    def same(self, label, paper, got):
        self.n += 1
        if str(paper).strip() != str(got).strip():
            self.bad += 1
            self.msgs.append(f"    {label:<48}paper '{paper}'  data '{got}'")

    def done(self):
        ok = self.bad == 0
        print(f"  {self.title:<46}{self.n - self.bad:>4}/{self.n:<5}"
              f"{'ok' if ok else 'MISMATCH'}"
              + (f"   worst {self.worst:.2g}" if self.worst else ""))
        for m in self.msgs:
            print(m)
        return ok


# --------------------------------------------------------------------------
def t31_xgbaudit():
    a = Audit("3.1  XGBoost default-direction audit")
    d = pd.read_csv(TAB / "T4_xgboost_default_direction.csv")
    rows = cells("tab02_xgbaudit.tex")
    v = nums(rows[0][1])
    a.eq("datasets audited", v[0], len(d), 0)
    a.eq("total splits", v[1], d.n_splits.sum(), 0)
    a.eq("max frac default-left", one(rows[1][1]), d.frac_default_left.max(), 5e-4)
    a.eq("max |NaN - +inf| difference", one(rows[2][1]),
         d.max_abs_diff_nan_vs_plus_inf.max(), 5e-4)
    return a.done()


def t32_rates():
    a = Audit("3.2  Realised missingness rates")
    d = pd.read_csv(TAB / "T3_realised_missingness.csv")
    label = {"MCAR": "MCAR", "MAR (rate-matched)": "MAR",
             "MNAR (upper-tail)": "MNAR", "MNAR2 (two-tailed)": "MNAR2"}
    for row in cells("tab03_rates.tex"):
        mech = label.get(row[0].strip())
        if mech is None:
            continue
        for j, rate in enumerate((0.1, 0.3, 0.5)):
            g = d[(d.mechanism == mech) & (np.isclose(d.rate, rate))]
            if g.empty:
                continue
            g = g.iloc[0]
            v = nums(row[j + 1])     # test mean, [train mean], (min, max)
            tag = f"{mech} r={rate}"
            a.eq(f"{tag} query mean", v[0], g.test_mean, 5.1e-4)
            a.eq(f"{tag} context mean", v[1], g.train_mean, 5.1e-4)
            a.eq(f"{tag} min", v[2], g.test_min, 5.1e-4)
            a.eq(f"{tag} max", v[3], g.test_max, 5.1e-4)
    return a.done()


def t33_datasets():
    a = Audit("3.3  Datasets")
    man = pd.read_csv(TAB / "dataset_manifest.csv")
    rows = [r for r in cells("tab04_datasets.tex") if len(r) >= 4]
    seen = 0
    for r in rows:
        name = dataset_name(r[0])
        g = man[man.name == name]
        if g.empty:
            continue
        g = g.iloc[0]
        seen += 1
        if len(r) >= 7:
            a.eq(f"{name} data ID", one(r[1]), g.dataset_id, 0)
            a.eq(f"{name} task ID", one(r[2]), g.task_id, 0)
            a.eq(f"{name} rows", one(r[4]), g.n_rows, 0)
            a.eq(f"{name} d", one(r[5]), g.n_numeric_predictors, 0)
            a.eq(f"{name} positive rate", one(r[6]), g.positive_rate, 5.1e-4)
    a.eq("datasets listed", seen, len(man), 0)
    a.eq("split total", man.n_train.sum() + man.n_test.sum(), man.n_rows.sum(), 0)
    return a.done()


def rank_biserial(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    if x.size == 0:
        return np.nan
    r = rankdata(np.abs(x))
    rp, rm = r[x > 0].sum(), r[x < 0].sum()
    return float((rp - rm) / (rp + rm))


def t41_primary():
    a = Audit("4.1  Primary contrast")
    t5 = pd.read_csv(TAB / "T5_primary_builtin_vs_mean.csv")
    R = pd.read_csv(RES)
    bi = R[R.config == "tabpfn__builtin"].set_index(KEY).auc
    mn = R[R.config == "tabpfn__mean"].set_index(KEY).auc
    D = (bi - mn).dropna().rename("d").reset_index()

    rows = [r for r in cells("tab06_primary.tex") if len(r) >= 7]
    i = 0
    for scen in ("test_only", "train_test"):
        for mech in MECHS:
            if i >= len(rows):
                break
            r = rows[i]; i += 1
            g = t5[(t5.scenario == scen) & (t5.mechanism == mech)]
            if g.empty:
                continue
            g = g.iloc[0]
            tag = f"{scen[:4]}/{mech}"
            v = nums(r[2])
            a.eq(f"{tag} dAUC", v[0], g["mean"], 5.1e-5)
            a.eq(f"{tag} CI lo", v[1], g.ci_lo, 5.1e-5)
            a.eq(f"{tag} CI hi", v[2], g.ci_hi, 5.1e-5)
            a.eq(f"{tag} datasets improved", one(r[3]), g.datasets_pos, 0)
            cell = D[(D.scenario == scen) & (D.mechanism == mech)]
            a.eq(f"{tag} rank-biserial", one(r[4]),
                 rank_biserial(cell.groupby("dataset").d.mean().values), 1.1e-3)
            a.eq(f"{tag} p_holm", one(r[5]), g.p_holm, max(g.p_holm * 0.05, 1e-6))
            v = nums(r[6])
            a.eq(f"{tag} RE estimate", v[0], g.mm_est, 5.1e-5)
            a.eq(f"{tag} RE CI lo", v[1], g.mm_lo, 5.1e-5)
            a.eq(f"{tag} RE CI hi", v[2], g.mm_hi, 5.1e-5)
    return a.done()


def t42_grid():
    a = Audit("4.2  Predictor x pathway grid")
    R = pd.read_csv(RES)
    dl = (R.groupby(["dataset", "scenario", "predictor", "pathway"])
            [["auc", "ece10", "brier"]].mean().reset_index())
    g = dl.groupby(["scenario", "predictor", "pathway"])[["auc", "ece10", "brier"]].mean()
    pw = {"Built-in": "builtin", "MissForest-style": "missforest",
          "MICE-style": "mice", "Mean": "mean",
          "Mean $+$ ext.\\ indicator": "mean+ind",
          "Built-in (internal mean)": "builtin",
          "Built-in (default directions)": "builtin"}
    pred = None
    for r in cells("tab07_grid.tex"):
        if len(r) < 8:
            continue
        p0 = re.sub(r"\\[a-zA-Z]+\s*|[{}]", "", r[0]).strip()
        if p0:
            pred = {"TabPFN-3": "tabpfn", "TabICL": "tabicl",
                    "XGBoost": "xgboost", "Logistic regression": "logreg"}.get(p0, pred)
        if pred is None:
            continue
        key = pw.get(r[1].strip())
        if key is None:
            continue
        for col, (metric, c_to, c_tt) in enumerate(
                [("auc", 2, 3), ("ece10", 4, 5), ("brier", 6, 7)]):
            for scen, ci in (("test_only", c_to), ("train_test", c_tt)):
                try:
                    want = g.loc[(scen, pred, key), metric]
                except KeyError:
                    continue
                a.eq(f"{pred}/{key} {metric} {scen[:4]}", one(r[ci]), want, 5.1e-5)
    return a.done()


def t44_shift():
    a = Audit("4.4  Shift association")
    d = pd.read_csv(TAB / "T8_shift_vs_penalty.csv")
    label = {"Wasserstein-1": "shift_wass_excess",
             "$|\\log$ variance ratio$|$": "shift_logvr_excess",
             "Standardised mean difference": "shift_smd_excess",
             "Population stability index": "shift_psi_excess"}
    rows = [r for r in cells("tab09_shift.tex") if len(r) >= 5]
    for i, r in enumerate(rows):
        scen = "test_only" if i < 4 else "train_test"
        m = label.get(r[1].strip())
        if m is None:
            continue
        g = d[(d.scenario == scen) & (d.shift_metric == m)]
        if g.empty:
            continue
        g = g.iloc[0]
        tag = f"{scen[:4]}/{m.replace('shift_', '').replace('_excess', '')}"
        v = nums(r[2])
        a.eq(f"{tag} beta", v[0], g.beta_per_sd, 5.1e-5)
        a.eq(f"{tag} CI lo", v[1], g.lo, 5.1e-5)
        a.eq(f"{tag} CI hi", v[2], g.hi, 5.1e-5)
        pv = r[3].strip()
        if "<" not in pv:
            a.eq(f"{tag} p_holm", one(pv), g.p_holm, max(g.p_holm * 0.05, 5e-5))
        elif not (g.p_holm < 0.001):
            a.eq(f"{tag} p_holm < .001", 0.0, 1.0, 0.5)
        a.eq(f"{tag} Spearman", one(r[4]), g.spearman_dataset_level, 5.1e-3)
    return a.done()


def ta1_perdataset():
    a = Audit("A.1  Per-dataset primary contrast")
    d = pd.read_csv(TAB / "T10_per_dataset_primary.csv", header=[0, 1], index_col=0)
    d = d.dropna(how="all")
    d.columns = [f"{a_}|{b_}" for a_, b_ in d.columns]
    # the paper orders mechanisms MCAR, MAR, MNAR, MNAR2 within each scenario
    order = [f"{s_}|{m_}" for s_ in ("test_only", "train_test") for m_ in MECHS]
    seen = 0
    for r in cells("tab11_perdataset.tex"):
        name = dataset_name(r[0])
        if name not in d.index:
            continue
        seen += 1
        row = d.loc[name]
        pv = nums(" ".join(r[1:]))
        for k, col in enumerate(order):
            if k < len(pv) and col in row.index:
                a.eq(f"{name} {col}", pv[k], float(row[col]), 5.1e-5)
    a.eq("datasets listed", seen, len(d), 0)
    return a.done()


def tb1_ece():
    a = Audit("B.1  ECE binning sensitivity")
    d = pd.read_csv(TAB / "T7b_ece_bin_sensitivity.csv")
    for r in cells("tab13_ece.tex"):
        scen = {"Test-only": "test_only", "Train-and-test": "train_test"}.get(r[0].strip())
        if scen is None:
            continue
        g = d[(d.scenario == scen) & (d.compared_to != "brier")]
        v = nums(r[1])
        a.eq(f"{scen[:4]} tau min", v[0], g.kendall_tau_vs_ece10.min(), 1.1e-3)
        a.eq(f"{scen[:4]} tau max", v[1], g.kendall_tau_vs_ece10.max(), 1.1e-3)
        v = nums(r[2])
        builtin_best = int((g.best_by_alt == "tabpfn__builtin").sum())
        a.eq(f"{scen[:4]} built-in ranked best", v[0], builtin_best, 0)
        a.eq(f"{scen[:4]} comparisons", v[1], len(g), 0)
        # fourth column: how many distinct configurations take top rank
        if len(r) >= 4:
            n_distinct = g.best_by_alt.nunique()
            words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                     "seven": 7, "eight": 8}
            txt = r[3].lower()
            claimed = next((v2 for k2, v2 in words.items() if k2 in txt),
                           1 if "only" in txt else None)
            if claimed is not None:
                a.eq(f"{scen[:4]} distinct top configs", claimed, n_distinct, 0)
    return a.done()


def tc1_compute():
    a = Audit("C.1  Compute")
    R = pd.read_csv(RES)
    m = R.groupby("config").fit_seconds.agg(["mean", "sum"])
    m["hours"] = m["sum"] / 3600.0
    name = {"TabPFN-3 built-in": "tabpfn__builtin", "TabPFN-3 $+$ mean": "tabpfn__mean",
            "TabPFN-3 $+$ mean $+$ ext.\\ indicator": "tabpfn__mean+ind",
            "TabPFN-3 $+$ MICE-style": "tabpfn__mice",
            "TabPFN-3 $+$ MissForest-style": "tabpfn__missforest",
            "TabICL built-in": "tabicl__builtin"}
    for r in cells("tab14_compute.tex"):
        if len(r) < 4:
            continue
        cfg = name.get(r[1].strip())
        if cfg is None or cfg not in m.index:
            continue
        a.eq(f"{cfg} mean s", one(r[2]), m.loc[cfg, "mean"], 5.1e-4)
        a.eq(f"{cfg} total hours", one(r[3]), m.loc[cfg, "hours"], 5.1e-4)

    # Revision rows, from the rev9 shards
    files = glob.glob(str(REV9 / "results" / "E1_shard*of*.csv"))
    if files:
        E1 = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        g = E1.groupby("arm").seconds.agg(["mean", "sum"])
        g["hours"] = g["sum"] / 3600.0
        for r in cells("tab14_compute.tex"):
            if len(r) >= 4 and "(E1)" in r[1]:
                got_m = [g.loc[k, "mean"] for k in ("builtin", "ko", "mean") if k in g.index]
                got_s = [g.loc[k, "hours"] for k in ("builtin", "ko", "mean") if k in g.index]
                for k, (p, q) in enumerate(zip(nums(r[2]), got_m)):
                    a.eq(f"E1 arm{k} mean s", p, q, 5.1e-3)
                for k, (p, q) in enumerate(zip(nums(r[3]), got_s)):
                    a.eq(f"E1 arm{k} total hours", p, q, 5.1e-3)
    return a.done()


def td1_extra():
    a = Audit("D.1  sign agreement and split share")
    d = pd.read_csv(REV9 / "analysis_out" / "E1_split_sensitivity.csv")
    for r in cells("tab15_hetero.tex"):
        if len(r) < 9:
            continue
        scen = "to" if "Test-only" in r[0] else "tt"
        g = d[(d.scenario == scen) & (d.mechanism == r[1].strip())]
        if g.empty:
            continue
        g = g.iloc[0]
        tag = f"{scen}/{r[1].strip()}"
        a.eq(f"{tag} sign agreement %", one(r[2]), 100 * g.sign_agreement, 0.51)
        a.eq(f"{tag} split share %", one(r[3]), 100 * g.split_var_share, 0.51)
    return a.done()


CHECKS = {
    "3.1": t31_xgbaudit, "3.2": t32_rates, "3.3": t33_datasets,
    "4.1": t41_primary, "4.2": t42_grid, "4.4": t44_shift,
    "A.1": ta1_perdataset, "B.1": tb1_ece, "C.1": tc1_compute, "D.1": td1_extra,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=None, help="audit one table, e.g. 4.1")
    args = ap.parse_args(argv)
    if not PAPER.is_dir():
        print("run from the repository root", file=sys.stderr)
        return 2

    names = [args.table] if args.table else list(CHECKS)
    print(f"auditing {len(names)} manuscript tables against the released artefacts\n")
    print(f"  {'table':<46}{'pass':>5}/{'total':<5}")
    results = {}
    for n in names:
        fn = CHECKS.get(n)
        if fn is None:
            print(f"  unknown table: {n}"); return 2
        try:
            results[n] = fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  {n}: ERROR {type(e).__name__}: {e}")
            results[n] = False
    bad = [n for n, ok in results.items() if not ok]
    print("\n" + ("all audited tables agree with the data"
                  if not bad else f"tables needing attention: {', '.join(bad)}"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
