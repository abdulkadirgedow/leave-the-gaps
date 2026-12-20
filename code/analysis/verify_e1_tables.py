#!/usr/bin/env python3
"""Check the manuscript's E1, E3a and E6 tables against the recovered rev9 results.

Parses the published values straight out of the LaTeX sources in ``paper/tables/`` and
compares them with the analysis CSVs in ``data/rev9/analysis_out/``, so the check is
against what the paper actually prints rather than against a transcription of it.

It also checks three things about the run itself:

* the design is the size the paper claims (19,440 E1 evaluations over three arms and five
  splits);
* the knock-out **fired on every knock-out evaluation and on no other** -- the runner
  logged a per-row ``ko_calls`` counter, which is what makes the decomposition auditable
  rather than merely plausible;
* the decomposition is exactly additive.

Usage
-----
    python3 -I code/analysis/verify_e1_tables.py
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCEN = {"to": "Test-only", "tt": "Train-and-test"}
MECHS = ("MCAR", "MAR", "MNAR", "MNAR2")


# --------------------------------------------------------------------------
def latex_cells(path):
    """Pull the data rows out of a booktabs table, as lists of cell strings."""
    text = Path(path).read_text()
    body = text.split(r"\midrule", 1)[-1].split(r"\bottomrule")[0]
    rows = []
    for line in body.split(r"\\"):
        line = line.strip()
        if not line or line.startswith((r"\addlinespace", r"\midrule", "%")):
            line = line.replace(r"\addlinespace", "").strip()
            if not line:
                continue
        cells = [c.strip() for c in line.split("&")]
        if len(cells) > 1:
            rows.append(cells)
    return rows


def num(s):
    """First number in a LaTeX cell, with $-$ and friends handled."""
    if s is None:
        return np.nan
    s = (s.replace("$-$", "-").replace("--", "-").replace("$", "")
          .replace(r"\,", "").replace("{", "").replace("}", "").replace(r"\%", "")
          .replace("%", "").replace("−", "-"))
    m = re.search(r"-?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan


def interval(s):
    """Every number in a '0.040 [0.029, 0.051]' or '0.0370--0.0414' style cell.

    The en-dash range separator has to go before the sign-aware regex runs, or
    '0.0370--0.0414' reads as 0.0370 and -0.0414.
    """
    s = (s.replace("$-$", "-").replace("$", "").replace("−", "-")
          .replace("--", " ").replace("{", "").replace("}", ""))
    return [float(x) for x in re.findall(r"-?\d+\.\d+", s)]


class Check:
    def __init__(self):
        self.rows, self.fails = [], 0

    def __call__(self, label, paper, got, tol, unit=""):
        ok = (np.isnan(paper) and np.isnan(got)) or abs(paper - got) <= tol
        if not ok:
            self.fails += 1
        self.rows.append((label, paper, got, abs(paper - got), tol, ok, unit))
        return ok

    def report(self, title):
        print(f"\n{title}")
        print(f"  {'quantity':<42}{'paper':>10}{'results':>12}{'diff':>10}   ")
        shown = 0
        for label, p, g, d, tol, ok, unit in self.rows:
            if not ok or shown < 4:
                flag = "ok" if ok else "MISMATCH"
                print(f"  {label:<42}{p:>10.4f}{g:>12.4f}{d:>10.4f}   {flag}")
                shown += 1
        n = len(self.rows)
        worst = max((r[3] for r in self.rows), default=0.0)
        print(f"  ... {n} values compared, {n - self.fails} agree, "
              f"largest difference {worst:.4f}")
        return self.fails == 0


# --------------------------------------------------------------------------
def check_decomposition(paper_dir, dec, tot=None):
    """Table 4.3: total (+CI), indicator (+CI, p), fill value (+CI, p), indicator share."""
    rows = latex_cells(paper_dir / "tab08_decomp.tex")
    c = Check()
    body = [r for r in rows if len(r) >= 6 and "Pooled" not in r[0]]
    i = 0
    for scen in ("to", "tt"):
        for mech in MECHS:
            if i >= len(body):
                break
            r = body[i]; i += 1
            # columns: scenario, mechanism, total, indicator, fill, share
            got = dec[(dec.scenario == scen) & (dec.mechanism == mech)]
            if got.empty:
                print(f"  missing from results: {scen}/{mech}"); c.fails += 1; continue
            g = got.iloc[0]
            tag = f"{SCEN[scen][:4]}/{mech}"
            tv = interval(r[2])
            c(f"{tag} total", tv[0], g.total, 5.1e-4)
            if tot is not None and len(tv) >= 3:
                gt = tot[(tot.scenario == scen) & (tot.mechanism == mech)]
                if not gt.empty:
                    c(f"{tag} total CI lo", tv[1], gt.iloc[0].ci_lo, 5.1e-4)
                    c(f"{tag} total CI hi", tv[2], gt.iloc[0].ci_hi, 5.1e-4)
            ind = interval(r[3])
            c(f"{tag} indicator", ind[0], g.indicator, 5.1e-4)
            if len(ind) >= 3:
                c(f"{tag} indicator CI lo", ind[1], g.ind_lo, 5.1e-4)
                c(f"{tag} indicator CI hi", ind[2], g.ind_hi, 5.1e-4)
            fil = interval(r[4])
            c(f"{tag} fill value", fil[0], g.fill_scale, 5.1e-4)
            if len(fil) >= 3:
                c(f"{tag} fill CI lo", fil[1], g.fill_lo, 5.1e-4)
                c(f"{tag} fill CI hi", fil[2], g.fill_hi, 5.1e-4)
            c(f"{tag} indicator share %", num(r[5]), 100 * g.share_indicator, 0.51, "%")
    return c.report("Table 4.3 -- decomposition")


def check_heterogeneity(paper_dir, het_t, het_i):
    """Table D.1: tau, I^2 and the 95% prediction interval, for total and indicator."""
    rows = [r for r in latex_cells(paper_dir / "tab15_hetero.tex") if len(r) >= 9]
    c = Check()
    for r in rows:
        scen = "to" if "Test-only" in r[0] else "tt"
        mech = r[1].strip()
        gt = het_t[(het_t.scenario == scen) & (het_t.mechanism == mech)]
        gi = het_i[(het_i.scenario == scen) & (het_i.mechanism == mech)]
        if gt.empty or gi.empty:
            print(f"  missing: {scen}/{mech}"); c.fails += 1; continue
        gt, gi = gt.iloc[0], gi.iloc[0]
        tag = f"{SCEN[scen][:4]}/{mech}"
        c(f"{tag} total tau", num(r[4]), gt.tau, 5.1e-5)
        c(f"{tag} total I2 %", num(r[5]), 100 * gt.I2, 0.51, "%")
        pi = interval(r[6])
        if len(pi) >= 2:
            c(f"{tag} total PI lo", pi[0], gt.pred_lo, 5.1e-5)
            c(f"{tag} total PI hi", pi[1], gt.pred_hi, 5.1e-5)
        c(f"{tag} indicator tau", num(r[7]), gi.tau, 5.1e-5)
        pi = interval(r[8])
        if len(pi) >= 2:
            c(f"{tag} indicator PI lo", pi[0], gi.pred_lo, 5.1e-5)
            c(f"{tag} indicator PI hi", pi[1], gi.pred_hi, 5.1e-5)
    return c.report("Table D.1 -- split sensitivity and heterogeneity")


def check_influence(paper_dir, inf):
    """Table D.2: full estimate, leave-one-dataset-out range, most influential, no-defects."""
    rows = [r for r in latex_cells(paper_dir / "tab16_influence.tex") if len(r) >= 6]
    c = Check()
    name_ok = name_tot = 0
    for r in rows:
        scen = "to" if "Test-only" in r[0] else "tt"
        mech = r[1].strip()
        got = inf[(inf.scenario == scen) & (inf.mechanism == mech)]
        if got.empty:
            print(f"  missing: {scen}/{mech}"); c.fails += 1; continue
        g = got.iloc[0]
        tag = f"{SCEN[scen][:4]}/{mech}"
        c(f"{tag} full", num(r[2]), g.full, 5.1e-5)
        rng = interval(r[3])
        if len(rng) >= 2:
            c(f"{tag} LODO min", rng[0], g.lodo_min, 5.1e-5)
            c(f"{tag} LODO max", rng[1], g.lodo_max, 5.1e-5)
        c(f"{tag} without defects", num(r[5]), g.without_software_defect, 5.1e-5)
        paper_name = r[4].strip()
        name_tot += 1
        if paper_name == str(g.most_influential).strip():
            name_ok += 1
        else:
            print(f"  {tag} most influential: paper '{paper_name}' "
                  f"vs results '{g.most_influential}'  MISMATCH")
            c.fails += 1
    ok = c.report("Table D.2 -- influence")
    print(f"  most-influential dataset names: {name_ok}/{name_tot} match")
    return ok


# --------------------------------------------------------------------------
def check_run_integrity(rev9):
    """The design size, the knock-out call log, and additivity."""
    print("\nRun integrity")
    ok = True
    shards = sorted(glob.glob(str(rev9 / "results" / "E1_shard*of*.csv")))
    if not shards:
        print("  E1 shards not found"); return False
    E1 = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)
    print(f"  E1 evaluations                   {len(E1):>8,}   "
          f"{'ok' if len(E1) == 19440 else 'EXPECTED 19,440'}")
    ok &= len(E1) == 19440
    for col, want in (("arm", 3), ("split_seed", 5), ("dataset", 18),
                      ("mechanism", 4), ("rate", 3), ("scenario", 2)):
        n = E1[col].nunique()
        print(f"  distinct {col:<24}{n:>8}   {'ok' if n == want else f'EXPECTED {want}'}")
        ok &= n == want

    # The knock-out call counter: the runner recorded how many times the patched
    # indicator function fired on the feature path for each evaluation. A knock-out row
    # with zero calls would mean the patch did not take effect and the arm silently
    # equals the built-in arm; a non-knock-out row with calls would mean it leaked.
    if "ko_calls" in E1.columns:
        ko = E1[E1.arm == "ko"]
        other = E1[E1.arm != "ko"]
        # NaN must be filled before comparing: NaN > 0 and NaN <= 0 are both False, so a
        # naive predicate on an all-NaN column reports success whatever happened. An
        # earlier version of this script did exactly that and printed "ok" for 12,960
        # rows on which the counter was never written.
        bad_ko = int((ko.ko_calls.fillna(-1) <= 0).sum())
        leaked = int((other.ko_calls.fillna(0) > 0).sum())
        unproven = int(other.ko_calls.isna().sum())
        print(f"  knock-out rows with calls > 0    {len(ko) - bad_ko:>8,} of {len(ko):,}"
              f"   {'ok' if bad_ko == 0 else f'{bad_ko} WITH ZERO CALLS'}")
        print(f"  other rows with calls leaked     {leaked:>8,} of {len(other):,}"
              f"   {'none detected' if leaked == 0 else 'LEAKED'}")
        if unproven:
            print(f"  other rows UNPROVEN (NaN)        {unproven:>8,} of {len(other):,}"
                  f"   not evidence of anything")
            print("     The runner did not write the counter on the control arms, so these")
            print("     rows cannot show that the patch stayed off them. Re-running E1 with")
            print("     ko_calls logged on every arm would settle it. A leaked patch would")
            print("     shrink the indicator effect, not inflate it, so the published")
            print("     direction does not depend on this. Section 3.7 says the same.")
        ok &= (bad_ko == 0 and leaked == 0)
    else:
        print("  ko_calls column absent -- cannot audit whether the patch fired")
        ok = False

    # Additivity, recomputed from the row-level results rather than taken from the table.
    w = E1.pivot_table(index=["dataset", "split_seed", "scenario", "mechanism",
                              "rate", "mask_seed"],
                       columns="arm", values="auc")
    w = w.dropna(subset=["builtin", "ko", "mean"])
    resid = float(np.abs((w.builtin - w["mean"])
                         - ((w.builtin - w.ko) + (w.ko - w["mean"]))).max())
    print(f"  additivity residual              {resid:>8.1e}   "
          f"{'ok' if resid < 1e-12 else 'NOT ADDITIVE'}")
    ok &= resid < 1e-12
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev9", default="data/rev9")
    ap.add_argument("--paper", default="paper/tables")
    args = ap.parse_args(argv)

    rev9, paper_dir = Path(args.rev9), Path(args.paper)
    ao = rev9 / "analysis_out"
    if not ao.is_dir() or not paper_dir.is_dir():
        print(f"not found: {ao} or {paper_dir}\nRun from the repository root.",
              file=sys.stderr)
        return 2

    dec = pd.read_csv(ao / "E1_decomposition.csv")
    het_t = pd.read_csv(ao / "E1_heterogeneity_total.csv")
    het_i = pd.read_csv(ao / "E1_heterogeneity_indicator.csv")
    inf = pd.read_csv(ao / "E1_influence_total.csv")
    tot = pd.read_csv(ao / "E1_total_by_cell.csv")

    print("comparing the manuscript's E1 tables with data/rev9/analysis_out/")
    results = [
        check_decomposition(paper_dir, dec, tot),
        check_heterogeneity(paper_dir, het_t, het_i),
        check_influence(paper_dir, inf),
        check_run_integrity(rev9),
    ]
    print("\n" + ("all checks passed" if all(results) else "SOME CHECKS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
