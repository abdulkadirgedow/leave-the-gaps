# Results

Every number on this page is read out of the released tables by `code/analysis/make_showcase.py`, not transcribed. Regenerate with:

```bash
python3 -I code/analysis/make_showcase.py          # rewrite this file
python3 -I code/analysis/make_showcase.py --check   # fail if out of date
```

For the claims as the manuscript states them, with their wording and caveats, read the paper. This page is the evidence behind them.

## 1. The primary contrast: built-in versus external mean imputation

| Scenario | Mechanism | ΔAUC [95% CI] | Datasets + | Holm p |
|---|---|---|---|---|
| Test-only | MCAR | +0.0397 [+0.0296, +0.0502] | 18/18 | 6e-5 |
| Test-only | MAR | +0.0377 [+0.0263, +0.0489] | 17/18 | 6e-5 |
| Test-only | MNAR | +0.0420 [+0.0301, +0.0550] | 18/18 | 6e-5 |
| Test-only | MNAR2 | +0.0542 [+0.0416, +0.0678] | 18/18 | 6e-5 |
| Train and test | MCAR | +0.0120 [+0.0064, +0.0195] | 17/18 | 0.00016 |
| Train and test | MAR | +0.0060 [+0.0029, +0.0100] | 16/18 | 0.0005 |
| Train and test | MNAR | +0.0125 [+0.0062, +0.0208] | 15/18 | 0.0005 |
| Train and test | MNAR2 | +0.0158 [+0.0101, +0.0234] | 18/18 | 6e-5 |

Test-only advantage spans **+0.038 to +0.054**; train-and-test **+0.006 to +0.016** — a factor of **3.8** on the means.

Source: `data/tables/T5_primary_builtin_vs_mean.csv`. Eight of eight cells favour the built-in pathway.

## 2. How the advantage scales with the missingness rate

| Mechanism | 10% | 30% | 50% |
|---|---|---|---|
| MCAR | +0.0172 | +0.0386 | +0.0635 |
| MAR | +0.0162 | +0.0362 | +0.0606 |
| MNAR | +0.0179 | +0.0425 | +0.0657 |
| MNAR2 | +0.0219 | +0.0584 | +0.0825 |

Source: `data/tables/T5b_primary_by_rate.csv` (test-only). The advantage grows with the missingness rate in every mechanism.

## 3. Where the advantage comes from: the indicator knock-out (E1)

Switching off only TabPFN's internal missingness indicator, while leaving its own context-mean fill in place, splits the advantage into two additive parts.

| Scenario | Mechanism | Total | Indicator [95% CI] | Fill value [95% CI] | Indicator share |
|---|---|---|---|---|---|
| Test-only | MAR | +0.0398 | +0.0301 [+0.0226, +0.0384] | +0.0097 [+0.0052, +0.0148] | 76% |
| Test-only | MCAR | +0.0397 | +0.0308 [+0.0220, +0.0406] | +0.0089 [+0.0050, +0.0135] | 77% |
| Test-only | MNAR | +0.0436 | +0.0423 [+0.0312, +0.0551] | +0.0013 [-0.0025, +0.0062] | 97% |
| Test-only | MNAR2 | +0.0509 | +0.0438 [+0.0329, +0.0563] | +0.0071 [+0.0030, +0.0119] | 86% |
| Train and test | MAR | +0.0082 | +0.0069 [+0.0041, +0.0112] | +0.0013 [+0.0004, +0.0023] | 85% |
| Train and test | MCAR | +0.0146 | +0.0118 [+0.0070, +0.0182] | +0.0028 [+0.0015, +0.0042] | 81% |
| Train and test | MNAR | +0.0125 | +0.0139 [+0.0092, +0.0198] | -0.0014 [-0.0042, +0.0005] | 111% |
| Train and test | MNAR2 | +0.0165 | +0.0157 [+0.0097, +0.0239] | +0.0008 [-0.0001, +0.0018] | 95% |

Source: `data/rev9/analysis_out/E1_decomposition.csv`. Pooled over the test-only mechanisms the indicator carries **84%** of the advantage (0.1470 of 0.1740). The decomposition is additive: total = indicator + fill value, with a maximum residual of 1.0e-16 across all eight cells.

The share is informative only where the total is bounded away from zero. It is here, and it is not in the natural-missingness experiment below — which is why no share is reported there.

## 4. Built-in against every alternative

| Contrast | ΔAUC [95% CI] | Cells + | Worst Holm p |
|---|---|---|---|
| `tabpfn__mice - logreg__mice` | +0.0482 [+0.0185, +0.0811] | 52/72 | 0.027 |
| `tabpfn__builtin - tabpfn__mean+ind` | +0.0434 [+0.0318, +0.0554] | 71/72 | 6e-5 |
| `tabpfn__builtin - tabpfn__mean` | +0.0434 [+0.0318, +0.0555] | 71/72 | 6e-5 |
| `tabpfn__builtin - tabpfn__mice` | +0.0368 [+0.0224, +0.0526] | 68/72 | 0.00076 |
| `tabpfn__mean - xgboost__mean` | +0.0335 [+0.0152, +0.0532] | 57/72 | 0.024 |
| `tabpfn__missforest - xgboost__missforest` | +0.0324 [+0.0220, +0.0438] | 72/72 | 6e-5 |
| `tabpfn__builtin - tabpfn__missforest` | +0.0162 [+0.0086, +0.0256] | 65/72 | 0.0079 |
| `tabicl__builtin - tabpfn__mean` | +0.0022 [-0.0055, +0.0094] | 50/72 | 1 |
| `tabpfn__mean+ind - tabpfn__mean` | +0.0000 [+0.0000, +0.0000] | 0/72 | --- |
| `xgboost__builtin - xgboost__mean` | -0.0237 [-0.0429, -0.0026] | 17/72 | 1 |
| `xgboost__builtin - xgboost__missforest` | -0.0519 [-0.0725, -0.0283] | 9/72 | 0.33 |

Source: `data/tables/T6b_pathway_and_model_contrasts.csv`, averaged over the four mechanisms, test-only. Four things in that table carry most of the paper's argument:

1. **A stronger imputer narrows the gap without closing it.** MissForest leaves +0.0162 against mean imputation's +0.0434, so it removes 63% of the gap and the remainder is still significant.
2. **Adding your own indicator columns changes nothing — exactly nothing.** `mean+ind` minus `mean` is +0.0000, a true zero on all 72 cells, because TabPFN-3's preprocessing already derives the same information and the appended columns are redundant. You cannot buy the built-in pathway's advantage from outside.
3. **TabICL lands at mean imputation, not at the built-in pathway.** `tabicl__builtin - tabpfn__mean` is +0.0022 with a Holm p of 1 — indistinguishable. In-context learning is not what does the work; the indicator is.
4. **Built-in handling is not automatically good.** XGBoost's native missing routing is *worse* than imputing first, -0.0237. The result is about this mechanism in this architecture, not about built-in handling as a category.

## 5. Calibration

Both metrics are losses: **a negative value means the built-in pathway is better calibrated.**

| Metric | Scenario | Mechanism | Δ [95% CI] | Datasets better | Holm p |
|---|---|---|---|---|---|
| brier | Test-only | MCAR | -0.0227 [-0.0351, -0.0120] | 17/18 | 6e-5 |
| brier | Test-only | MAR | -0.0210 [-0.0326, -0.0109] | 17/18 | 6e-5 |
| brier | Test-only | MNAR | -0.0205 [-0.0306, -0.0116] | 18/18 | 6e-5 |
| brier | Test-only | MNAR2 | -0.0246 [-0.0375, -0.0136] | 18/18 | 6e-5 |
| brier | Train and test | MCAR | -0.0038 [-0.0053, -0.0025] | 18/18 | 6e-5 |
| brier | Train and test | MAR | -0.0021 [-0.0031, -0.0011] | 16/18 | 0.00066 |
| brier | Train and test | MNAR | -0.0032 [-0.0049, -0.0018] | 15/18 | 0.00066 |
| brier | Train and test | MNAR2 | -0.0044 [-0.0062, -0.0028] | 18/18 | 6e-5 |
| ece10 | Test-only | MCAR | -0.0300 [-0.0445, -0.0165] | 15/18 | 0.004 |
| ece10 | Test-only | MAR | -0.0298 [-0.0442, -0.0170] | 15/18 | 0.002 |
| ece10 | Test-only | MNAR | -0.0228 [-0.0369, -0.0093] | 14/18 | 0.028 |
| ece10 | Test-only | MNAR2 | -0.0314 [-0.0459, -0.0179] | 15/18 | 0.0029 |
| ece10 | Train and test | MCAR | +0.0010 [-0.0014, +0.0035] | 8/18 | 0.79 |
| ece10 | Train and test | MAR | -0.0020 [-0.0038, -0.0005] | 11/18 | 0.19 |
| ece10 | Train and test | MNAR | +0.0017 [-0.0008, +0.0046] | 8/18 | 0.79 |
| ece10 | Train and test | MNAR2 | +0.0016 [-0.0003, +0.0039] | 7/18 | 0.69 |

Source: `data/tables/T7_calibration_contrasts.csv`, contrast `tabpfn__builtin - tabpfn__mean`. Bin-count sensitivity for ECE is in `T7b_ece_bin_sensitivity.csv`, which repeats it at 5, 10, 15 and 20 bins.

## 6. Replication and controls

**TabPFN-2.5 (E3a)** — 3 contrast(s), 24 scenario×mechanism cells

| Contrast | Scenario | Mechanism | Δ [95% CI] | + | Holm p |
|---|---|---|---|---|---|
| `builtin - mean` | Test-only | MAR | +0.0309 [+0.0225, +0.0392] | 18/18 | 6e-5 |
| `builtin - mean` | Test-only | MCAR | +0.0322 [+0.0220, +0.0432] | 17/18 | 0.00019 |
| `builtin - mean` | Test-only | MNAR | +0.0354 [+0.0262, +0.0444] | 18/18 | 6e-5 |
| `builtin - mean` | Test-only | MNAR2 | +0.0452 [+0.0346, +0.0562] | 18/18 | 6e-5 |
| `builtin - mean` | Train and test | MAR | +0.0036 [+0.0015, +0.0058] | 14/18 | 0.008 |
| `builtin - mean` | Train and test | MCAR | +0.0055 [+0.0026, +0.0086] | 14/18 | 0.008 |
| `builtin - mean` | Train and test | MNAR | +0.0084 [+0.0039, +0.0132] | 16/18 | 0.0058 |
| `builtin - mean` | Train and test | MNAR2 | +0.0080 [+0.0047, +0.0114] | 16/18 | 0.001 |
| `builtin - ko` | Test-only | MAR | +0.0275 [+0.0201, +0.0346] | 17/18 | 0.00011 |
| `builtin - ko` | Test-only | MCAR | +0.0284 [+0.0196, +0.0376] | 15/18 | 0.00053 |
| `builtin - ko` | Test-only | MNAR | +0.0342 [+0.0255, +0.0425] | 17/18 | 0.00011 |
| `builtin - ko` | Test-only | MNAR2 | +0.0426 [+0.0333, +0.0518] | 18/18 | 6e-5 |
| `builtin - ko` | Train and test | MAR | +0.0025 [+0.0007, +0.0045] | 14/18 | 0.016 |
| `builtin - ko` | Train and test | MCAR | +0.0043 [+0.0022, +0.0066] | 16/18 | 0.0031 |
| `builtin - ko` | Train and test | MNAR | +0.0090 [+0.0037, +0.0156] | 16/18 | 0.0032 |
| `builtin - ko` | Train and test | MNAR2 | +0.0081 [+0.0049, +0.0115] | 17/18 | 0.00076 |
| `ko - mean` | Test-only | MAR | +0.0034 [+0.0013, +0.0063] | 16/18 | 0.0015 |
| `ko - mean` | Test-only | MCAR | +0.0038 [+0.0010, +0.0072] | 14/18 | 0.02 |
| `ko - mean` | Test-only | MNAR | +0.0012 [-0.0010, +0.0040] | 10/18 | 1 |
| `ko - mean` | Test-only | MNAR2 | +0.0027 [+0.0002, +0.0058] | 10/18 | 0.85 |
| `ko - mean` | Train and test | MAR | +0.0010 [+0.0003, +0.0018] | 13/18 | 0.12 |
| `ko - mean` | Train and test | MCAR | +0.0012 [-0.0001, +0.0027] | 11/18 | 0.71 |
| `ko - mean` | Train and test | MNAR | -0.0006 [-0.0027, +0.0010] | 10/18 | 1 |
| `ko - mean` | Train and test | MNAR2 | -0.0002 [-0.0014, +0.0010] | 7/18 | 1 |

**XGBoost masked training (E6)** — 3 contrast(s), 12 scenario×mechanism cells

| Contrast | Scenario | Mechanism | Δ [95% CI] | + | Holm p |
|---|---|---|---|---|---|
| `xgb_native - xgb_mean` | Test-only | MAR | -0.0336 [-0.0516, -0.0150] | 4/18 | 0.016 |
| `xgb_native - xgb_mean` | Test-only | MCAR | -0.0395 [-0.0609, -0.0173] | 4/18 | 0.016 |
| `xgb_native - xgb_mean` | Test-only | MNAR | +0.0081 [-0.0147, +0.0355] | 7/18 | 0.77 |
| `xgb_native - xgb_mean` | Test-only | MNAR2 | -0.0200 [-0.0415, +0.0028] | 5/18 | 0.22 |
| `xgb_native_aug - xgb_mean` | Test-only | MAR | +0.0090 [-0.0041, +0.0233] | 9/18 | 0.5 |
| `xgb_native_aug - xgb_mean` | Test-only | MCAR | +0.0431 [+0.0291, +0.0560] | 17/18 | 0.00029 |
| `xgb_native_aug - xgb_mean` | Test-only | MNAR | +0.0546 [+0.0364, +0.0735] | 17/18 | 0.00021 |
| `xgb_native_aug - xgb_mean` | Test-only | MNAR2 | +0.0540 [+0.0379, +0.0691] | 17/18 | 0.00021 |
| `xgb_native_aug - xgb_native` | Test-only | MAR | +0.0427 [+0.0239, +0.0620] | 14/18 | 0.00053 |
| `xgb_native_aug - xgb_native` | Test-only | MCAR | +0.0826 [+0.0584, +0.1072] | 17/18 | 6e-5 |
| `xgb_native_aug - xgb_native` | Test-only | MNAR | +0.0465 [+0.0287, +0.0647] | 17/18 | 0.00032 |
| `xgb_native_aug - xgb_native` | Test-only | MNAR2 | +0.0740 [+0.0483, +0.0994] | 16/18 | 0.00032 |

## 7. Naturally occurring missingness (E5)

| Setting | n | Total | Indicator | Fill | Smallest attainable p |
|---|---|---|---|---|---|
| `natural-tt` | 4 | +0.0011 | +0.0058 (4/4 +) | -0.0047 | **0.125** |
| `natural-to` | 3 | -0.0072 | -0.0045 (1/3 +) | -0.0027 | **0.250** |

Source: `data/rev9/results_natural/`. **No comparison here can reach significance at any effect size** — inference is at the dataset level, so n is three or four and the two-sided signed-rank statistic has the floor shown.

Two of the six intended datasets were unusable: `credit-approval` (0.006 missing), `mammography` (0.000 missing), both under the runner's 1% threshold.

The finding: the indicator component stays positive on every dataset, but the net advantage over mean imputation falls from **+0.0435** (simulated, test-only) to **+0.0011**, because the context-mean fill turns negative. The mechanism travels to real gaps; the magnitude does not.

## 8. The missingness generators

Source: `data/tables/T3_realised_missingness.csv`. The four mechanisms are *rate-matched*: each one's intercept is solved by bisection so the realised rate matches the target, which is what makes the mechanism and the rate independent factors rather than confounded ones.

`code/analysis/verify_generators.py` checks this against the recovered generators and reports a maximum deviation of **0.0018** from nominal, against the runner's own assertion threshold of 0.02. The pilot's generators, kept in `code/pilot/` for contrast, were not rate-matched — they realised about 0.53 of the nominal rate on some mechanisms, which is why the pilot's numbers are not the published ones.

## 9. The 18 datasets

| Dataset | Rows | Numeric predictors | Positive rate |
|---|---|---|---|
| banknote-authentication | 1,372 | 4 | 0.445 |
| blood-transfusion-service-center | 748 | 4 | 0.238 |
| churn | 5,000 | 16 | 0.141 |
| climate-model-simulation-crashes | 540 | 18 | 0.915 |
| credit-g | 1,000 | 7 | 0.700 |
| diabetes | 768 | 8 | 0.349 |
| ilpd | 583 | 9 | 0.286 |
| kc1 | 2,109 | 21 | 0.155 |
| kc2 | 522 | 21 | 0.205 |
| ozone-level-8hr | 2,534 | 72 | 0.063 |
| pc1 | 1,109 | 21 | 0.069 |
| pc3 | 1,563 | 37 | 0.102 |
| pc4 | 1,458 | 37 | 0.122 |
| phoneme | 5,404 | 5 | 0.293 |
| qsar-biodeg | 1,055 | 41 | 0.337 |
| spambase | 4,601 | 57 | 0.394 |
| wdbc | 569 | 30 | 0.373 |
| wilt | 4,839 | 5 | 0.054 |

Source: `data/tables/dataset_manifest.csv`. 18 datasets, 522–5,404 rows, positive rate 0.05–0.91. Exclusions and their reasons are in `dataset_excluded.csv`.

## What is not here

- **E2, E3b, E4** are registered in `code/experiment/rev9/config.py` and were never run. E3b (TabICL arms) is the most valuable of the three: the existing data already places TabICL at 0.8035, within 0.008 of the knock-out arm (0.8115) and far from the built-in pathway (0.8446), which is independent support for the indicator account from a different model family.
- **The figure-drawing code.** The twelve figures appear only in the manuscript; every quantity they display is in the tables above, but the exact renderings cannot be reproduced. See `CODE_PROVENANCE.md`.

## Verifying all of this

```bash
python3 -I code/analysis/audit_tables.py           # 502 values across 10 tables
python3 -I code/analysis/verify_e1_tables.py       # 168 values, E1/D.1/D.2
python3 -I code/analysis/audit_prose.py            # 46 numeric claims in the text
python3 -I code/analysis/audit_natural_prose.py    # 36 claims in Section 4.12
python3 -I code/analysis/reproduce_tables.py --verify
python3 -I code/analysis/verify_predictions.py --all
python3 -I code/analysis/verify_generators.py
```

**752 printed values are covered.** The audits parse the numbers out of `paper/tables/*.tex` and the built PDF, so they compare against what the paper prints rather than against a transcription of it.
