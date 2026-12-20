#!/usr/bin/env python
"""E5: naturally incomplete datasets (Major concern 5).

Hidden values are unknown here, so only predictive metrics are compared. Two settings per dataset:
  natural-tt : random stratified split of the data as observed (missing in both partitions);
  natural-to : the context is restricted to COMPLETE training rows (a clean development set) and the
               query keeps all test rows with their natural gaps (deployment-time missingness).
               Skipped if fewer than 50 complete training rows or one class is absent.
Arms: TabPFN-3 built-in, indicator knock-out, mean, MissForest-style; XGBoost native.

Usage: python run_natural.py --device cuda:0 [--dryrun --synthetic]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
import imputers
import metrics
import models
from indicator_ablation import CALLS, knockout_indicator

SPLITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # small datasets: 10 repeated stratified splits


def load_natural(name, version, synthetic=False):
    if synthetic:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=500, n_features=8, random_state=abs(hash(name)) % 997)
        rng = np.random.default_rng(1)
        X[rng.random(X.shape) < 0.15] = np.nan
        return X, y
    from sklearn.datasets import fetch_openml
    b = fetch_openml(name=name, version=version, as_frame=True, parser="auto")
    X = b.data.select_dtypes(include=[np.number]).to_numpy(float)
    t = b.target.astype(str)
    classes = sorted(pd.unique(t))
    if len(classes) != 2:
        raise ValueError(f"{name}: not binary ({len(classes)} classes)")
    return X, (t.to_numpy() == classes[1]).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dryrun", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, "E5_natural.csv")
    summary = []
    tab = "dryrun" if a.dryrun else "tabpfn3"
    xgb = "dryrun" if a.dryrun else "xgb"
    for name, ver in C.NATURAL_DATASETS:
        try:
            X, y = load_natural(name, ver, a.synthetic)
        except Exception as e:
            print(f"skip {name}: {e}")
            continue
        keep = ~np.all(np.isnan(X), 0)
        X = X[:, keep]
        frac = float(np.isnan(X).mean())
        summary.append(dict(dataset=name, n=len(y), d=X.shape[1], missing_frac=frac,
                            complete_rows=int((~np.isnan(X).any(1)).sum()), pos_rate=float(y.mean())))
        print(summary[-1])
        if frac < 0.01:
            print(f"skip {name}: <1% missing numeric cells")
            continue
        for sseed in SPLITS:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=sseed)
            settings = {"natural-tt": (Xtr, ytr)}
            cc = ~np.isnan(Xtr).any(1)
            if cc.sum() >= 50 and len(np.unique(ytr[cc])) == 2:
                settings["natural-to"] = (Xtr[cc], ytr[cc])
            for setting, (Xc, yc) in settings.items():
                rows = []
                base = dict(exp="E5", dataset=name, setting=setting, split_seed=sseed, n_context=len(yc),
                            miss_test=float(np.isnan(Xte).mean()), miss_context=float(np.isnan(Xc).mean()))
                clf = None
                for arm in ("builtin", "ko", "mean", "missforest", "xgb_native"):
                    t0, row = time.time(), dict(base, arm=arm)
                    try:
                        if arm in ("builtin", "ko"):
                            clf = clf or models.make_model(tab, a.device).fit(Xc, yc)
                            if arm == "ko" and not a.dryrun:
                                b0 = CALLS["feature_zeroed"]
                                with knockout_indicator():
                                    p = models.proba(clf, Xte)
                                row["ko_calls"] = CALLS["feature_zeroed"] - b0
                            else:
                                p = models.proba(clf, Xte)
                        elif arm == "xgb_native":
                            p = models.proba(models.make_model(xgb, a.device).fit(Xc, yc), Xte)
                        else:
                            Xc_i, Xte_i = imputers.impute(arm, Xc, Xte, sseed)
                            p = models.proba(models.make_model(tab, a.device).fit(Xc_i, yc), Xte_i)
                        row.update(metrics.all_metrics(yte, p))
                    except Exception as e:
                        row["error"] = f"{type(e).__name__}: {e}"
                    row["seconds"] = time.time() - t0
                    rows.append(row)
                pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "E5_dataset_summary.csv"), index=False)


if __name__ == "__main__":
    main()
