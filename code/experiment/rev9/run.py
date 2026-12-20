#!/usr/bin/env python
"""Run one experiment of the revision (E1, E2, E3a, E3b, E4, E6). Resumable and shardable.

Examples (Kaggle, 2 x T4):
    python run.py --exp E1 --device cuda:0 --shard 0/2 &
    python run.py --exp E1 --device cuda:1 --shard 1/2 &
    python run.py --exp E2 --dataset-subset kc1,pc1  # quick check
    python run.py --exp E1 --dryrun --synthetic      # offline plumbing test, no OpenML / weights
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
import imputers
import metrics
import missingness as miss
import models
from indicator_ablation import CALLS, knockout_indicator


# ------------------------------------------------------------------ data
def load_dataset(name: str, synthetic: bool = False):
    if synthetic:
        from sklearn.datasets import make_classification
        rng = abs(hash(name)) % 1000
        X, y = make_classification(n_samples=600, n_features=10, n_informative=5, random_state=rng,
                                   weights=[0.7, 0.3])
        return X.astype(float), y.astype(int)
    from sklearn.datasets import fetch_openml
    did, _ = C.DATASETS[name]
    b = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = b.data.select_dtypes(include=[np.number]).to_numpy(float)
    classes = sorted(pd.unique(b.target.astype(str)))
    y = (b.target.astype(str).to_numpy() == classes[1]).astype(int)   # labels encoded in sorted order
    return X, y


# ------------------------------------------------------------------ one condition
def run_condition(exp, cfg, ds, X, y, mech, rate, scen, mseed, sseed, args):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=sseed)
    m = miss.Mechanism(mech, rate, seed=mseed).fit(Xtr, ytr)
    Mte = m.mask(Xte, yte)
    Mtr = m.mask(Xtr, ytr) if (scen == "tt" and mech != C.OUTAGE) else np.zeros_like(Xtr, dtype=bool)
    if mech == C.OUTAGE and scen == "tt":
        return []   # outage is a deployment-only pattern
    Xtr_m, Xte_m = miss.apply(Xtr, Mtr), miss.apply(Xte, Mte)
    base = dict(exp=exp, model=cfg["model"] if not args.dryrun else "dryrun", dataset=ds,
                family=C.DATASETS.get(ds, ("", "synthetic"))[1], mechanism=mech, rate=rate, scenario=scen,
                mask_seed=mseed, split_seed=sseed, real_rate_test=float(Mte.mean()),
                real_rate_train=float(Mtr.mean()), n_train=len(ytr), n_test=len(yte), d=X.shape[1])
    rows, preds = [], {"y": yte}
    model_name = "dryrun" if args.dryrun else cfg["model"]
    fitted_builtin = None
    for arm in cfg["arms"]:
        t0 = time.time()
        row = dict(base, arm=arm)
        try:
            if arm in ("builtin", "ko"):
                if fitted_builtin is None:
                    fitted_builtin = models.make_model(model_name, args.device).fit(Xtr_m, ytr)
                if arm == "builtin":
                    p = models.proba(fitted_builtin, Xte_m)
                else:
                    if args.dryrun:
                        p = models.proba(fitted_builtin, Xte_m)   # no indicator to knock out in the GBDT
                        row["note"] = "dryrun: ko == builtin"
                    else:
                        before = CALLS["feature_zeroed"]
                        with knockout_indicator():
                            p = models.proba(fitted_builtin, Xte_m)
                        row["ko_calls"] = CALLS["feature_zeroed"] - before
                        assert row["ko_calls"] > 0, "knock-out patch did not fire"
            elif arm.startswith("xgb"):
                if arm == "xgb_native":
                    clf = models.make_model(model_name, args.device).fit(Xtr_m, ytr)
                    p = models.proba(clf, Xte_m)
                elif arm == "xgb_native_aug":
                    # learn default directions: add a masked copy of the training data (fresh draw, same mechanism)
                    m_aug = miss.Mechanism(mech, rate, seed=mseed + 1000).fit(Xtr, ytr)
                    Xaug = np.vstack([Xtr_m, miss.apply(Xtr, m_aug.mask(Xtr, ytr))])
                    clf = models.make_model(model_name, args.device).fit(Xaug, np.concatenate([ytr, ytr]))
                    p = models.proba(clf, Xte_m)
                elif arm == "xgb_mean":
                    Xtr_i, Xte_i = imputers.impute("mean", Xtr_m, Xte_m, mseed)
                    p = models.proba(models.make_model(model_name, args.device).fit(Xtr_i, ytr), Xte_i)
            else:  # external imputer arm
                Xtr_i, Xte_i = imputers.impute(arm, Xtr_m, Xte_m, mseed)
                clf = models.make_model(model_name, args.device).fit(Xtr_i, ytr)
                p = models.proba(clf, Xte_i)
                row.update({f"q_{k}": v for k, v in imputers.quality(Xte, Xte_i, Mte, Xtr).items()})
                ctx = Xtr_i
                row.update({f"shift_{k}": v for k, v in metrics.shift(ctx, Xte_i, Xtr).items()})
                row.update({f"base_{k}": v for k, v in metrics.shift(Xtr, Xte, Xtr).items()})
            row.update(metrics.all_metrics(yte, p))
            preds[arm] = p.astype(np.float32)
        except Exception as e:  # keep going; record the failure
            row["error"] = f"{type(e).__name__}: {e}"
            if args.verbose:
                traceback.print_exc()
        row["seconds"] = time.time() - t0
        rows.append(row)
    if args.save_preds:
        key = f"{exp}_{ds}_{mech}_{rate}_{scen}_{mseed}_{sseed}"
        np.savez_compressed(os.path.join(args.out, "preds", key + ".npz"), **preds)
    return rows


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(C.EXPERIMENTS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dataset-subset", default="")
    ap.add_argument("--dryrun", action="store_true", help="GBDT instead of foundation models (plumbing test)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic datasets instead of OpenML")
    ap.add_argument("--save-preds", action="store_true", default=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = C.EXPERIMENTS[args.exp]
    os.makedirs(os.path.join(args.out, "preds"), exist_ok=True)
    si, sn = map(int, args.shard.split("/"))
    out_csv = os.path.join(args.out, f"{args.exp}_shard{si}of{sn}.csv")
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(prev[["dataset", "mechanism", "rate", "scenario", "mask_seed", "split_seed"]]
                   .astype(str).agg("|".join, axis=1))
    with open(os.path.join(args.out, f"{args.exp}_environment.json"), "w") as f:
        json.dump(dict(versions=models.versions(), config=cfg, args=vars(args)), f, indent=1, default=str)

    names = [d for d in C.DATASETS if not args.dataset_subset or d in args.dataset_subset.split(",")]
    grid = list(itertools.product(names, cfg["mechanisms"], C.RATES, cfg["scenarios"], cfg["seeds"], cfg["splits"]))
    grid = [g for i, g in enumerate(grid) if i % sn == si]
    cache = {}
    t_start = time.time()
    for i, (ds, mech, rate, scen, mseed, sseed) in enumerate(grid):
        k = "|".join(map(str, (ds, mech, rate, scen, mseed, sseed)))
        if k in done:
            continue
        if ds not in cache:
            cache = {ds: load_dataset(ds, args.synthetic)}   # keep one dataset in memory
        X, y = cache[ds]
        rows = run_condition(args.exp, cfg, ds, X, y, mech, rate, scen, mseed, sseed, args)
        if rows:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        if i % 10 == 0:
            el = time.time() - t_start
            print(f"[{args.exp} {si}/{sn}] {i+1}/{len(grid)} conditions, {el/60:.1f} min elapsed", flush=True)


if __name__ == "__main__":
    main()
