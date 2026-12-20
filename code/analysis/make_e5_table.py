#!/usr/bin/env python3
"""Build the E5 table (Section 4.13) and its machine-readable companion.

Every printed value is computed here from E5_natural.csv, so the table and the
released CSV cannot drift apart. Run with -I.

At three and four datasets a cluster bootstrap is not trustworthy -- with n=3 the
resampled mean takes only ten distinct values -- so this table prints every
dataset instead of an interval. That is also the whole sample, which is the most
honest thing to show at this size.

Usage
-----
    python3 -I make_e5_table.py <E5_natural.csv> <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

# E1 pooled test-only, from Table 8, for the side-by-side row.
E1_TEST_ONLY = {"total": 0.0435, "indicator": 0.0367, "fill": 0.0070}

SETTING_LABEL = {
    "natural-tt": r"Natural, train \& test",
    "natural-to": "Natural, test-only",
}
PRETTY = {"colic": "colic", "cylinder-bands": "cylinder-bands",
          "hepatitis": "hepatitis", "sick": "sick",
          "credit-approval": "credit-approval", "mammography": "mammography"}


def fmt(x: float) -> str:
    """Four decimals, LaTeX minus, explicit plus so signs are scannable."""
    if pd.isna(x):
        return "---"
    s = f"{abs(x):.4f}"
    if x < 0:
        return f"$-${s}"
    return f"$+${s}" if x > 0 else f"\\phantom{{$+$}}{s}"


def main(res_path: str, outdir: str) -> int:
    R = pd.read_csv(res_path)
    out = Path(outdir)

    key = ["dataset", "split_seed", "setting"]
    w = R.pivot_table(index=key, columns="arm", values="auc").reset_index()
    w = w.dropna(subset=["builtin", "ko", "mean"])
    w["total"] = w.builtin - w["mean"]
    w["indicator"] = w.builtin - w.ko
    w["fill"] = w.ko - w["mean"]

    resid = (w.total - (w.indicator + w.fill)).abs().max()
    assert resid < 1e-9, f"decomposition not additive, residual {resid}"

    rows = []          # for the CSV
    body: list[str] = []  # for the table

    for setting in ("natural-tt", "natural-to"):
        g = w[w.setting == setting]
        if g.empty:
            continue
        per = g.groupby("dataset")[["total", "indicator", "fill"]].mean()
        n = len(per)
        first = True
        for ds, r in per.iterrows():
            label = SETTING_LABEL[setting] if first else ""
            body.append(f"{label} & {PRETTY[ds]} & {fmt(r.total)} & "
                        f"{fmt(r.indicator)} & {fmt(r.fill)} \\\\")
            first = False
            rows.append(dict(setting=setting, dataset=ds, n_datasets=n,
                             total=r.total, indicator=r.indicator, fill=r.fill,
                             n_splits=int((g.dataset == ds).sum())))
        # the aggregate row, with the sign count that carries the information
        agg = {c: per[c].mean() for c in ("total", "indicator", "fill")}
        signs = {c: f"{int((per[c] > 0).sum())}/{n}" for c in
                 ("total", "indicator", "fill")}
        body.append(r"\addlinespace")
        body.append(
            f"\\textit{{mean}} ($n={n}$) & & "
            + " & ".join(f"\\textbf{{{fmt(agg[c])}}} \\,{signs[c]}"
                         for c in ("total", "indicator", "fill"))
            + r" \\")
        pvals = {}
        for c in ("total", "indicator", "fill"):
            v = per[c]
            pvals[c] = (wilcoxon(v).pvalue if (v != 0).any() and len(v) > 1
                        else float("nan"))
        floor = 2.0 / (2 ** n)
        body.append(
            r"\textit{p} (floor " + f"{floor:.3f}) & & "
            + " & ".join(f"{pvals[c]:.3f}" for c in ("total", "indicator", "fill"))
            + r" \\")
        body.append(r"\midrule")
        rows.append(dict(setting=setting, dataset="__mean__", n_datasets=n,
                         total=agg["total"], indicator=agg["indicator"],
                         fill=agg["fill"],
                         p_total=pvals["total"], p_indicator=pvals["indicator"],
                         p_fill=pvals["fill"], p_floor=floor,
                         signs_total=signs["total"],
                         signs_indicator=signs["indicator"],
                         signs_fill=signs["fill"]))

    body.append(
        r"\textit{Simulated, test-only} & \textit{18 datasets} & "
        + " & ".join(f"\\textit{{{fmt(E1_TEST_ONLY[c])}}}"
                     for c in ("total", "indicator", "fill"))
        + r" \\")
    rows.append(dict(setting="simulated-test-only (Table 8)", dataset="__pooled__",
                     n_datasets=18, **E1_TEST_ONLY))

    tex = r"""\begin{table}[!t]
\centering
\caption{The decomposition on naturally occurring missingness, every dataset shown.}
\label{tab:natural}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}llrrr@{}}
\toprule
Setting & Dataset & Total & Indicator & Fill value \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\floatnote{TabPFN-3, $\Delta$AUC against external mean imputation, Eq.~\eqref{eq:decomp};
dataset-level means over ten repeated stratified splits. Indicator: built-in $-$ knock-out.
Fill value: knock-out $-$ external mean. Counts beside each mean give the datasets on which
the component was positive. Because inference is at the dataset level, $n$ is three or four
here, and the two-sided signed-rank statistic is discrete: the floor is the smallest
attainable $p$, so no comparison in this table can reach $\alpha=0.05$ whatever the effect
size. No interval estimates are given, as a cluster bootstrap over three clusters is not
trustworthy; the full sample is printed instead. The final row repeats the pooled test-only
simulated result from Table~\ref{tab:decomp} for comparison.}
\end{table}
"""
    (out / "tab09b_natural.tex").write_text(tex)
    df = pd.DataFrame(rows)
    return tex, df


if __name__ == "__main__":
    tex, df = main(sys.argv[1], sys.argv[2])
    print(tex)
    print("\n=== machine-readable companion ===")
    print(df.to_string(index=False))
