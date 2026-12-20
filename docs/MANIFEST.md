# Manifest

Every file in the repository, what it holds, and the conventions needed to read it.

## Design, in one place

| Factor | Levels | Count |
|---|---|---|
| Dataset | OpenML, numeric predictors only | 18 |
| Scenario | `test_only`, `train_test` | 2 |
| Mechanism | `MCAR`, `MAR`, `MNAR`, `MNAR2` | 4 |
| Rate | 0.1, 0.3, 0.5 | 3 |
| Seed | 0, 1, 2 | 3 |
| Configuration | predictor x pathway | 10 |

18 x 2 x 4 x 3 x 3 = 1,296 cells, each evaluated under 10 configurations: **12,960
evaluations**. One prediction file per cell, one results row per evaluation.

`test_only` corrupts the query partition alone, leaving the context clean — the
deployment-time case. `train_test` corrupts both.

### The 10 configurations

| Configuration | Predictor | Pathway |
|---|---|---|
| `tabpfn__builtin` | TabPFN-3 | its own NaN-indicator and context-mean pathway |
| `tabpfn__mean` | TabPFN-3 | external mean imputation |
| `tabpfn__mice` | TabPFN-3 | external MICE-style iterative imputation |
| `tabpfn__missforest` | TabPFN-3 | external MissForest-style imputation |
| `tabpfn__mean+ind` | TabPFN-3 | external mean plus external indicator columns |
| `tabicl__builtin` | TabICL | its own pathway |
| `xgboost__builtin` | XGBoost | native default-direction routing |
| `xgboost__mean` | XGBoost | external mean imputation |
| `xgboost__missforest` | XGBoost | external MissForest-style imputation |
| `logreg__mice` | logistic regression | external MICE-style imputation |

Every predictor is at library defaults. `config` in the results CSV is just
`predictor__pathway` joined, and is redundant with those two columns.

## `data/phase3_results.csv`

12,960 rows x 28 columns. The spine of the archive: every published number traces to it.

**Keys.** `dataset`, `dataset_id` (OpenML), `scenario`, `mechanism`, `rate`, `seed`,
`predictor`, `pathway`, `config`. The first eight uniquely identify a row.

**Realised missingness.** `realised_train`, `realised_test` — the fraction of cells
actually masked in each partition, as distinct from the nominal `rate`. These are what the
paper reports, because the generators calibrate to a target rather than hitting it
exactly. Observed ranges: train 0.0000–0.5115 (0.0000 throughout the `test_only` scenario,
by construction), test 0.0756–0.5267.

**Performance.** `auc` (ROC AUC), `brier`, `logloss`.

**Calibration.** `ece10`, `ece5`, `ece15`, `ece20` — expected calibration error at four
equal-width bin counts, carried so the paper's bin-count sensitivity analysis is
checkable. `ece_em15` is the equal-mass variant at 15 bins. `ece10` is the primary.

**Cost.** `fit_seconds`, wall-clock for that evaluation.

**Distribution shift.** `shift_smd`, `shift_logvr`, `shift_wass`, `shift_psi` —
standardised mean difference, log variance ratio, Wasserstein-1 distance and population
stability index between the processed feature distributions of the two partitions, averaged
over features. Each has an `_excess` form, which subtracts the shift already present
between the clean partitions, isolating what the missingness handling added.

These eight columns are **empty for the three `builtin` configurations** (3 x 1,296 =
3,888 rows). A built-in pathway produces no imputed feature matrix to compare, so the
measure is undefined rather than zero. `reproduce_tables.py` drops non-finite values
rather than treating them as zero.

## `data/tables/` — 14 generated tables

| File | Contents |
|---|---|
| `dataset_manifest.csv` | the 18 datasets: OpenML id, task id, version, rows, features, numeric predictors, dropped non-numeric columns by name, constant-in-train count, positive class and rate, split sizes |
| `dataset_excluded.csv` | 2 candidates excluded, with the reason for each |
| `T3_realised_missingness.csv` | realised rates by mechanism, scenario and nominal rate |
| `realised_missingness_detail.csv` | the same, per dataset |
| `T4_xgboost_default_direction.csv` | XGBoost native routing audit |
| `T5_primary_builtin_vs_mean.csv` | the primary contrast, 8 cells, with random-effects columns |
| `T5b_primary_by_rate.csv` | the primary contrast split by rate |
| `T6_factorial_means.csv` | mean performance by predictor x pathway |
| `T6b_pathway_and_model_contrasts.csv` | 11 pathway and architecture contrasts |
| `T7_calibration_contrasts.csv` | 9 calibration contrasts, on ECE and Brier |
| `T7b_ece_bin_sensitivity.csv` | ECE across bin counts |
| `T8_shift_vs_penalty.csv` | association of the AUC penalty with the four shift measures |
| `T9_secondary_contrasts.csv` | 5 secondary contrasts |
| `T10_per_dataset_primary.csv` | the primary contrast per dataset |

Contrast tables share a schema: `scenario`, `mechanism`, `contrast`, `metric`, `n_obs` and
`mean_obs` (row level, 162 rows per cell), then the dataset-level inference — `n_datasets`
(18), `mean`, `median`, `ci_lo`, `ci_hi` (cluster bootstrap), `datasets_pos`,
`datasets_neg`, `p_wilcoxon`, `p_holm`. `T5` adds `mm_*` for the DerSimonian–Laird summary.

`contrast` reads `left - right`, so a positive `mean` favours the left configuration.

## `predictions/` — 1,296 NPZ files

```
{dataset}__{scenario}__{mechanism}__{rate}__{seed}.npz
```

`rate` appears as written in the filename (`0.1`, `0.3`, `0.5`); parse it as a float rather
than matching the string. Dataset names contain hyphens but never a double underscore, so
splitting on `__` is safe.

Each file holds:

| Array | Shape | Contents |
|---|---|---|
| `y_test` | (n_test,) int64 | true labels for the query partition |
| `mask_test` | (n_test, n_features) bool | which cells the generator masked |
| `{predictor}__{pathway}` | (n_test,) float32 | predicted probability of the positive class |

Ten probability arrays per file. Stored as float32, which is exact enough for
probability-scale metrics but creates rank ties in saturating predictors — see
`REPRODUCIBILITY.md` before recomputing AUC from these.

`mask_test` makes subgroup analysis possible: performance on rows with no missing cells
versus rows with many, which the archive supports and the paper does not report.

## `data/splits/` — 18 NPZ files

`{dataset}.npz`, each with `train` and `test` index arrays into the OpenML table as
downloaded. 70/30 stratified, split seed 42. The actual indices, so a reader reproduces the
partition rather than re-deriving it.

## `data/environment.json`

Python 3.12.13, torch 2.10.0+cu128, CUDA 12.8, Tesla T4, cuDNN deterministic. Package
versions for tabpfn 8.5.0, tabicl 2.2.0, xgboost 3.4.1, scikit-learn 1.6.1, numpy 2.0.2,
pandas 2.3.3, scipy 1.16.3, statsmodels 0.14.6, openml 0.15.1. Model checkpoints:
`tabpfn-v3-classifier-v3_default.ckpt` and `tabicl-classifier-v2-20260212.ckpt`.

The `config` block is the run configuration: mechanisms, rates, scenarios, 3 seeds, split
seed 42, `MAR_OBS_FRACTION` 0.25 and `BETA` 1.0. Those last two are the parameters that
distinguish the published generators from the pilot's.

## `data/implementation_diagnostics.json`

Introspection of TabPFN-3 at run time: the resolved checkpoint path, the architecture name,
`tabpfn_use_nan_indicators: true` confirming the indicator pathway was active, and the full
`InferenceConfig` including both preprocessing transforms.

It also records
`test_only_builtin_vs_builtin+ind_max_abs_diff: 0.0` — adding external indicator columns on
top of the built-in pathway changed nothing at all in the test-only scenario, which is the
evidence that the built-in pathway's indicators already carry that information.

## `data/rev9/` — the decomposition experiments

`results/` holds the per-evaluation shards and logs: `E1_shard{0,1}of2.csv` (19,440 rows
between them), `E3a_shard*` (3,888) and `E6_shard*` (1,944), each with an
`E*_environment.json`, plus `preds/` with 8,424 NPZ prediction files.

E1's rows carry the usual metrics plus `cal_slope` and `cal_intercept` for the logistic
recalibration, four distribution-shift measures with their clean-partition baselines, and
**`ko_calls`** — how many times the patched indicator function fired on the feature path
during that evaluation. That column is what makes the ablation auditable: all 6,480
knock-out rows have `ko_calls > 0` and all 12,960 other rows have zero, so the knock-out
provably acted on exactly the evaluations it was supposed to.

Arms are `builtin`, `ko` and `mean`; scenarios are `to` and `tt`; split seeds are 0, 1, 2,
3 and 42, the last being the Phase 3 split.

`analysis_out/` holds the 24 generated tables plus `hypothesis_family_registry.csv`, which
records the multiplicity families, and `E5_decomposition.csv` described below.

## `data/rev9/results_natural/` — E5, naturally incomplete data

Held separately from `results/` because E5 generates no masks, so it carries none of the
mask-seed or realised-rate columns the other experiments share.

`E5_natural.csv` — 350 rows, one per dataset × setting × split × arm:

| Column | Meaning |
|---|---|
| `exp` | always `E5` |
| `dataset`, `split_seed` | OpenML task, and which of the ten repeated stratified splits |
| `setting` | `natural-tt` (data as observed) or `natural-to` (context restricted to complete rows) |
| `n_context` | context rows after any restriction |
| `miss_test`, `miss_context` | realised missing fraction in each partition. `miss_context` is exactly 0 throughout `natural-to`, by construction — this is what makes the indicator feature out-of-distribution at query time there |
| `arm` | `builtin`, `ko`, `mean`, `missforest`, `xgb_native` |
| `auc`, `brier`, `ece5/10/15/20`, `ece15m`, `cal_slope`, `cal_intercept` | metrics |
| `seconds` | wall time for that evaluation |
| `ko_calls` | knock-out firings, as in E1. Non-zero on all 70 `ko` rows, zero on all 280 others |

`E5_dataset_summary.csv` — one row per candidate dataset: `n`, `d`, `missing_frac`,
`complete_rows`, `pos_rate`. This is the file that records why two of the six intended
datasets were unusable: `mammography` has `missing_frac` 0.000 and `credit-approval` 0.006,
both under the runner's 1% threshold.

`analysis_out/E5_decomposition.csv` — derived components per setting and dataset: `total`,
`indicator`, `fill`, with `n_datasets`, `n_splits`, the three Wilcoxon p-values, `p_floor`
(the smallest attainable two-sided p at that n) and the sign counts. Generated by
`code/analysis/make_e5_table.py`, which also writes the manuscript's table.

## Not in this release

The manuscript source, the compiled PDF, the figure files and the Springer conversion are
not part of this repository; the manuscript's copyright passes to the publisher. What is
included from the paper is `paper/tables/`, the generated LaTeX tables exactly as printed,
which the verification scripts parse and compare against the data in `data/`.

The code that drew the twelve manuscript figures was never preserved. See
`CODE_PROVENANCE.md`.
