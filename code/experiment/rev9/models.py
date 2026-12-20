"""Predictors. `dryrun` replaces the foundation models with a NaN-capable GBDT to test plumbing offline."""
from __future__ import annotations

import numpy as np


def make_model(name: str, device: str = "auto", seed: int = 0):
    if name == "tabpfn3":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V3, device=device, random_state=seed)
    elif name == "tabpfn25":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5, device=device, random_state=seed)
    elif name == "tabicl":
        from tabicl import TabICLClassifier
        clf = TabICLClassifier(device=None if device == "auto" else device, random_state=seed)
    elif name == "xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(tree_method="hist", random_state=seed, n_jobs=-1)
    elif name == "dryrun":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(name)
    if name.startswith("tabpfn"):
        # the knock-out reuses one fitted object for two predictions; that is only valid when
        # fit() does not run the network (no cached context activations).
        assert clf.fit_mode in ("fit_preprocessors", "low_memory"), clf.fit_mode
    return clf


def proba(clf, X):
    return clf.predict_proba(X)[:, 1]


def versions() -> dict:
    out = {}
    for pkg in ("tabpfn", "tabicl", "xgboost", "sklearn", "numpy", "torch", "scipy", "pandas"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "?")
        except Exception:
            out[pkg] = "not installed"
    return out
