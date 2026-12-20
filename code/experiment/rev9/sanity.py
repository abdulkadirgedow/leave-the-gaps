#!/usr/bin/env python
"""Sanity check in a fresh interpreter: weights load, and the indicator knock-out fires and changes
TabPFN-3 / TabPFN-2.5 predictions on real data (kc1, MCAR 30% test-only)."""
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import missingness as miss
import models
from indicator_ablation import CALLS, knockout_indicator
from run import load_dataset

import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X, y = load_dataset("kc1")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
m = miss.Mechanism("MCAR", 0.3, seed=0).fit(Xtr, ytr)
Xte_m = miss.apply(Xte, m.mask(Xte, yte))
ok = True
for name in ("tabpfn3", "tabpfn25"):
    t = time.time()
    try:
        clf = models.make_model(name, dev).fit(Xtr, ytr)
        p_b = models.proba(clf, Xte_m)
        b0 = CALLS["feature_zeroed"]
        with knockout_indicator():
            p_k = models.proba(clf, Xte_m)
        fired = CALLS["feature_zeroed"] - b0
        print(f"{name}: AUC built-in {roc_auc_score(yte, p_b):.4f} | knock-out {roc_auc_score(yte, p_k):.4f} | "
              f"patch fired {fired}x | mean |dp| {np.abs(p_b - p_k).mean():.4f} | {time.time() - t:.0f}s", flush=True)
        ok &= fired > 0
    except Exception as e:
        ok = False
        print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
print("SANITY OK" if ok else "SANITY FAILED")
raise SystemExit(0 if ok else 1)
