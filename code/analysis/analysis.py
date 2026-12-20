#!/usr/bin/env python
"""Statistical analysis for the revision. Reads results/*.csv, writes tables to analysis_out/.

Covers: indicator decomposition (E1), split sensitivity (E1), hierarchical / heterogeneity analysis,
influence (leave-one-dataset-out, leave-one-family-out), hypothesis-family registry with Holm
correction, baseline robustness incl. imputation diagnostics (E2), second model (E3), new missingness
patterns (E4), natural data (E5), XGBoost routing (E6), calibration slope/intercept, and the
shift-penalty association at fixed missingness rate.

Usage: python analysis.py --res results --out analysis_out
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

warnings.filterwarnings("ignore")
KEYS = ["dataset", "mechanism", "rate", "scenario", "mask_seed", "split_seed"]
FAMILIES = []   # (family, n_comparisons, correction, description) -> written as the registry table


# ------------------------------------------------------------------ helpers
def load(res, exp):
    fs = glob.glob(os.path.join(res, f"{exp}_shard*.csv"))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "error" in d:
        bad = d["error"].notna().sum()
        if bad:
            print(f"  {exp}: {bad} failed rows dropped")
        d = d[d["error"].isna()]
    return d.drop_duplicates(KEYS + ["arm"])


def paired(d, a, b, metric="auc"):
    """Condition-level paired difference a - b."""
    w = d.pivot_table(index=KEYS + ["family"], columns="arm", values=metric).reset_index()
    w = w.dropna(subset=[a, b])
    w["delta"] = w[a] - w[b]
    return w


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cluster_boot(x_by_ds, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x_by_ds)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    return np.percentile(bs, [2.5, 97.5])


def dataset_level(w, by=("scenario", "mechanism")):
    """Average within dataset per cell, then Wilcoxon + bootstrap over datasets."""
    by = list(by)
    g = w.groupby(by + ["dataset"])["delta"].mean().reset_index()
    out = []
    for cell, s in g.groupby(by):
        x = s["delta"].to_numpy()
        try:
            p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        except ValueError:
            p = np.nan
        lo, hi = cluster_boot(x)
        n = len(x)
        r_rb = (np.sum(np.sign(x) * pd.Series(np.abs(x)).rank().to_numpy()) /
                (n * (n + 1) / 2)) if n else np.nan
        out.append(dict(zip(by, cell if isinstance(cell, tuple) else (cell,)),
                        mean=x.mean(), ci_lo=lo, ci_hi=hi, n_pos=int((x > 0).sum()), n=n, r_rb=r_rb, p=p))
    t = pd.DataFrame(out)
    if len(t):
        t["p_holm"] = holm(t["p"].fillna(1))
    return t


def register(family, table, desc):
    FAMILIES.append(dict(family=family, n_comparisons=len(table), correction="Holm (within family)",
                         description=desc))


def mixed_model(w, with_split=True):
    """delta ~ 0 + cell + (1|dataset) + (1|dataset:cell) [+ (1|dataset:split)], REML.
    Returns fixed effects table and a diagnostics dict."""
    import statsmodels.formula.api as smf
    w = w.copy()
    w["cell"] = w["scenario"] + "_" + w["mechanism"] + "_" + w["rate"].astype(str)
    w["ds_cell"] = w["dataset"] + ":" + w["cell"]
    w["ds_split"] = w["dataset"] + ":" + w["split_seed"].astype(str)
    vc = {"ds_cell": "0 + C(ds_cell)"}
    if with_split and w["split_seed"].nunique() > 1:
        vc["ds_split"] = "0 + C(ds_split)"
    md = smf.mixedlm("delta ~ 0 + C(cell)", w, groups="dataset", vc_formula=vc, re_formula="1")
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        fit = md.fit(reml=True, method=["lbfgs", "powell"])
    try:
        resid = np.asarray(fit.resid)
        singular = False
    except ValueError:   # singular RE covariance (e.g. a variance component estimated at 0)
        resid = np.asarray(fit.model.endog - fit.model.exog @ fit.fe_params.values)
        singular = True
    diag = dict(converged=bool(fit.converged), singular_re=singular, n_warnings=len(ws),
                warnings="; ".join(sorted({str(x.message)[:80] for x in ws}))[:400],
                var_dataset=float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size else np.nan,
                vcomp=dict(zip(fit.model.exog_vc.names, fit.vcomp)) if hasattr(fit, "vcomp") else {},
                resid_sd=float(np.std(resid)), resid_skew=float(pd.Series(resid).skew()),
                resid_kurt=float(pd.Series(resid).kurt()), loglik=float(fit.llf))
    fe = pd.DataFrame({"coef": fit.fe_params, "ci_lo": fit.conf_int().iloc[:len(fit.fe_params), 0],
                       "ci_hi": fit.conf_int().iloc[:len(fit.fe_params), 1]})
    return fe, diag, resid


def dersimonian_laird(w):
    """Random-effects meta-analysis of per-dataset mean deltas within each scenario x mechanism cell:
    pooled effect, between-dataset SD tau, I^2. Within-dataset variance from condition replicates."""
    out = []
    for (scen, mech), s in w.groupby(["scenario", "mechanism"]):
        g = s.groupby("dataset")["delta"]
        yi, vi = g.mean().to_numpy(), (g.var(ddof=1) / g.count()).to_numpy()
        vi = np.where(vi <= 0, np.nanmin(vi[vi > 0]) if np.any(vi > 0) else 1e-8, vi)
        wi = 1 / vi
        fixed = np.sum(wi * yi) / np.sum(wi)
        Q = np.sum(wi * (yi - fixed) ** 2)
        k = len(yi)
        tau2 = max(0.0, (Q - (k - 1)) / (np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)))
        wr = 1 / (vi + tau2)
        mu = np.sum(wr * yi) / np.sum(wr)
        se = np.sqrt(1 / np.sum(wr))
        I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
        out.append(dict(scenario=scen, mechanism=mech, pooled=mu, ci_lo=mu - 1.96 * se, ci_hi=mu + 1.96 * se,
                        tau=np.sqrt(tau2), I2=I2, k=k,
                        pred_lo=mu - 1.96 * np.sqrt(tau2 + se ** 2), pred_hi=mu + 1.96 * np.sqrt(tau2 + se ** 2)))
    return pd.DataFrame(out)


def influence(w):
    """Leave-one-dataset-out and leave-one-family-out: min / max of the cell means and sign stability."""
    rows = []
    for (scen, mech), s in w.groupby(["scenario", "mechanism"]):
        dsm = s.groupby(["dataset", "family"])["delta"].mean().reset_index()
        full = dsm["delta"].mean()
        lodo = [dsm[dsm.dataset != d]["delta"].mean() for d in dsm.dataset]
        lofo = {f: dsm[dsm.family != f]["delta"].mean() for f in dsm.family.unique()}
        rows.append(dict(scenario=scen, mechanism=mech, full=full, lodo_min=min(lodo), lodo_max=max(lodo),
                         most_influential=dsm.dataset.iloc[int(np.argmax(np.abs(np.array(lodo) - full)))],
                         without_software_defect=lofo.get("software-defect", np.nan),
                         lofo_min=min(lofo.values()), sign_stable=bool(min(lodo) > 0 or max(lodo) < 0)))
    return pd.DataFrame(rows)


def split_sensitivity(w):
    """Per dataset x cell: delta per split; share of splits with the same sign as the dataset mean;
    variance share due to split (ICC-like)."""
    g = w.groupby(["scenario", "mechanism", "dataset", "split_seed"])["delta"].mean().reset_index()
    rows = []
    for (scen, mech), s in g.groupby(["scenario", "mechanism"]):
        piv = s.pivot(index="dataset", columns="split_seed", values="delta")
        ds_mean = piv.mean(1)
        agree = (np.sign(piv).eq(np.sign(ds_mean), axis=0)).to_numpy().mean()
        between_ds = ds_mean.var(ddof=1)
        within = piv.var(axis=1, ddof=1).mean()
        per_split = piv.mean(0)
        rows.append(dict(scenario=scen, mechanism=mech, n_splits=piv.shape[1], sign_agreement=agree,
                         split_var_share=within / (within + between_ds) if (within + between_ds) > 0 else np.nan,
                         cell_mean_min_over_splits=per_split.min(), cell_mean_max_over_splits=per_split.max()))
    return pd.DataFrame(rows)


def shift_fixed_rate(d, arms):
    """Penalty vs excess W1 within each rate (rate held fixed), across imputers/datasets/mechanisms."""
    w = d.pivot_table(index=KEYS, columns="arm", values="auc").reset_index()
    rows = []
    for arm in arms:
        sub = d[d.arm == arm][KEYS + ["shift_w1", "base_w1"]].merge(w[KEYS + ["builtin", arm]], on=KEYS)
        sub["penalty"] = sub["builtin"] - sub[arm]
        sub["excess_w1"] = sub["shift_w1"] - sub["base_w1"]
        for (scen, rate), s in sub.groupby(["scenario", "rate"]):
            if len(s) > 5:
                rho, p = spearmanr(s["excess_w1"], s["penalty"])
                rows.append(dict(arm=arm, scenario=scen, rate=rate, n=len(s), spearman=rho, p=p))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="analysis_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    save = lambda df, name: (df.to_csv(os.path.join(a.out, name), index=False), print(f"  wrote {name}"))

    # ---------------- E1: indicator decomposition, split robustness, heterogeneity
    d = load(a.res, "E1")
    if d is not None:
        print("E1")
        tot, ind, fill = paired(d, "builtin", "mean"), paired(d, "builtin", "ko"), paired(d, "ko", "mean")
        t_tot, t_ind, t_fill = dataset_level(tot), dataset_level(ind), dataset_level(fill)
        register("E1-total", t_tot, "built-in vs external mean, 8 scenario x mechanism cells (replication over 5 splits)")
        register("E1-indicator", t_ind, "built-in vs indicator knock-out (fill held fixed), 8 cells")
        register("E1-fill", t_fill, "knock-out vs external mean (indicator absent in both; fill scale differs), 8 cells")
        dec = t_tot[["scenario", "mechanism", "mean"]].rename(columns={"mean": "total"})
        dec = dec.merge(t_ind[["scenario", "mechanism", "mean", "ci_lo", "ci_hi", "p_holm"]]
                        .rename(columns={"mean": "indicator", "ci_lo": "ind_lo", "ci_hi": "ind_hi", "p_holm": "ind_p"}))
        dec = dec.merge(t_fill[["scenario", "mechanism", "mean", "ci_lo", "ci_hi", "p_holm"]]
                        .rename(columns={"mean": "fill_scale", "ci_lo": "fill_lo", "ci_hi": "fill_hi", "p_holm": "fill_p"}))
        dec["share_indicator"] = dec["indicator"] / dec["total"]
        save(dec, "E1_decomposition.csv")
        save(t_tot, "E1_total_by_cell.csv")
        for name, w in (("total", tot), ("indicator", ind)):
            fe, diag, resid = mixed_model(w)
            fe.to_csv(os.path.join(a.out, f"E1_mixed_{name}_fixed.csv"))
            pd.Series(diag, dtype=object).to_csv(os.path.join(a.out, f"E1_mixed_{name}_diagnostics.csv"))
            np.save(os.path.join(a.out, f"E1_mixed_{name}_residuals.npy"), np.asarray(resid))
            print(f"  mixed model ({name}): converged={diag['converged']}, resid skew={diag['resid_skew']:.2f}")
        save(dersimonian_laird(tot), "E1_heterogeneity_total.csv")
        save(dersimonian_laird(ind), "E1_heterogeneity_indicator.csv")
        save(influence(tot), "E1_influence_total.csv")
        save(influence(ind), "E1_influence_indicator.csv")
        save(split_sensitivity(tot), "E1_split_sensitivity.csv")
        # rate held fixed: does the indicator effect still grow? (to vs tt by rate)
        save(dataset_level(ind, by=("scenario", "rate")), "E1_indicator_by_rate.csv")
        # calibration deltas
        for met in ("brier", "ece10", "cal_slope", "cal_intercept"):
            save(dataset_level(paired(d, "builtin", "mean", met)), f"E1_{met}_builtin_vs_mean.csv")
            save(dataset_level(paired(d, "builtin", "ko", met)), f"E1_{met}_builtin_vs_ko.csv")

    # ---------------- E2: baselines
    d = load(a.res, "E2")
    if d is not None:
        print("E2")
        arms = [x for x in d.arm.unique() if x not in ("builtin",)]
        rows = []
        for arm in arms:
            t = dataset_level(paired(d, "builtin", arm))
            t.insert(0, "vs", arm)
            rows.append(t)
            register(f"E2-builtin-vs-{arm}", t, f"built-in vs {arm}, 8 cells (original split)")
        save(pd.concat(rows), "E2_builtin_vs_imputers.csv")
        qcols = [c for c in d.columns if c.startswith("q_") or c.startswith("shift_")]
        save(d.groupby(["arm", "scenario"])[qcols + ["auc", "brier", "seconds"]].mean().reset_index(),
             "E2_imputation_quality.csv")
        sw = d.groupby(["arm", "dataset"])["q_max_abs_z"].max().unstack(0)
        save(sw.reset_index(), "E2_max_abs_z_by_dataset.csv")
        extreme = {"pc1", "pc3", "kc1"}
        rows = []
        for arm in arms:
            w = paired(d, "builtin", arm)
            for lab, ww in (("all", w), ("without_pc1_pc3_kc1", w[~w.dataset.isin(extreme)])):
                t = dataset_level(ww)
                t.insert(0, "subset", lab); t.insert(0, "vs", arm)
                rows.append(t)
        save(pd.concat(rows), "E2_with_without_extreme_datasets.csv")
        save(shift_fixed_rate(d, [x for x in arms if x != "mean"] + ["mean"]), "E2_shift_penalty_fixed_rate.csv")

    # ---------------- E3: second model within-model; TabICL control
    for exp, pairs in (("E3a", [("builtin", "mean"), ("builtin", "ko"), ("ko", "mean")]),
                       ("E3b", [("builtin", "mean"), ("builtin", "missforest")])):
        d = load(a.res, exp)
        if d is not None:
            print(exp)
            rows = []
            for x, y in pairs:
                t = dataset_level(paired(d, x, y)); t.insert(0, "contrast", f"{x} - {y}"); rows.append(t)
                register(f"{exp}-{x}-vs-{y}", t, f"{exp}: {x} vs {y}, 8 cells")
            save(pd.concat(rows), f"{exp}_contrasts.csv")

    # ---------------- E4: new patterns
    d = load(a.res, "E4")
    if d is not None:
        print("E4")
        rows = []
        for x, y in (("builtin", "mean"), ("builtin", "ko"), ("ko", "mean"), ("builtin", "missforest")):
            t = dataset_level(paired(d, x, y)); t.insert(0, "contrast", f"{x} - {y}"); rows.append(t)
            register(f"E4-{x}-vs-{y}", t, f"E4 (BLOCK, MNARY, OUTAGE): {x} vs {y}")
        save(pd.concat(rows), "E4_contrasts.csv")

    # ---------------- E5: natural data
    fs = glob.glob(os.path.join(a.res, "E5_natural*.csv"))
    if fs:
        print("E5")
        d = pd.concat([pd.read_csv(f) for f in fs])
        d = d[d.get("error", pd.Series(index=d.index, dtype=object)).isna()]
        w = d.pivot_table(index=["dataset", "setting", "split_seed"], columns="arm", values="auc").reset_index()
        rows = []
        for arm in [c for c in w.columns if c not in ("dataset", "setting", "split_seed", "builtin")]:
            s = w.dropna(subset=["builtin", arm]).assign(delta=lambda x: x["builtin"] - x[arm])
            g = s.groupby(["setting", "dataset"])["delta"].agg(["mean", "std", "count"]).reset_index()
            g.insert(0, "vs", arm)
            rows.append(g)
        save(pd.concat(rows), "E5_natural_by_dataset.csv")

    # ---------------- E6: XGBoost
    d = load(a.res, "E6")
    if d is not None:
        print("E6")
        rows = []
        for x, y in (("xgb_native", "xgb_mean"), ("xgb_native_aug", "xgb_mean"), ("xgb_native_aug", "xgb_native")):
            t = dataset_level(paired(d, x, y)); t.insert(0, "contrast", f"{x} - {y}"); rows.append(t)
            register(f"E6-{x}-vs-{y}", t, f"E6: {x} vs {y}, test-only, 4 mechanisms")
        save(pd.concat(rows), "E6_contrasts.csv")

    if FAMILIES:
        save(pd.DataFrame(FAMILIES), "hypothesis_family_registry.csv")


if __name__ == "__main__":
    main()
