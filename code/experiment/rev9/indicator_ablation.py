"""Indicator knock-out for TabPFN (v2, v2.5, v2.6, 3) — tested against tabpfn 8.5.0.

TabPFN's encoder computes a per-cell NaN/Inf indicator *before* filling missing cells with the
context (train-row) mean, and concatenates the indicator to the cell values before the embedding
layer. `knockout_indicator()` zeroes the FEATURE indicator only, leaving
  * the internal context-mean fill (same value, same scale),
  * every sklearn-side preprocessing step (quantile / squashing transforms, SVD, fingerprint),
  * the TARGET-side indicator (which marks unlabelled query rows and must not be touched)
unchanged. Built-in vs knock-out therefore differ ONLY in whether the network is told which
cells were missing.

Usage:
    from indicator_ablation import knockout_indicator
    with knockout_indicator():
        proba = clf.predict_proba(X_test_with_nans)
"""
from __future__ import annotations

import contextlib
import importlib
import sys

import torch

# feature-path methods that call _generate_nan_and_inf_indicator, per architecture module
_FEATURE_CALLERS = {
    "tabpfn.architectures.tabpfn_v3": {"_preprocess_raw"},
    "tabpfn.architectures.tabpfn_v2_6": {"_preprocess_and_embed_features"},
    "tabpfn.architectures.tabpfn_v2_5": {"_preprocess_and_embed_features"},
    "tabpfn.architectures.tabpfn_v2": {"_embed_features"},
}

# counters so a run can PROVE the patch fired (log these with every result row)
CALLS = {"feature_zeroed": 0, "target_passthrough": 0}


def _make_wrapper(original, feature_callers):
    def wrapper(x: torch.Tensor, *args, **kwargs):
        caller = sys._getframe(1).f_code.co_name
        out = original(x, *args, **kwargs)
        if caller in feature_callers:
            CALLS["feature_zeroed"] += 1
            return torch.zeros_like(out)
        CALLS["target_passthrough"] += 1
        return out
    return wrapper


@contextlib.contextmanager
def knockout_indicator():
    patched = []
    try:
        for modname, callers in _FEATURE_CALLERS.items():
            try:
                mod = importlib.import_module(modname)
            except ImportError:
                continue
            orig = getattr(mod, "_generate_nan_and_inf_indicator", None)
            if orig is None:
                continue
            setattr(mod, "_generate_nan_and_inf_indicator", _make_wrapper(orig, callers))
            patched.append((mod, orig))
        if not patched:
            raise RuntimeError("No TabPFN architecture module could be patched; check the tabpfn version.")
        yield
    finally:
        for mod, orig in patched:
            setattr(mod, "_generate_nan_and_inf_indicator", orig)
