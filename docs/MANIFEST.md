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

## `figures/`

`run/` holds the three PNGs the original run emitted directly: `Fig2_gap_vs_rate`,
`Fig3_forest`, `Fig7_factorial_heatmap`.

The twelve manuscript figures are **not** duplicated here. They live where they are built
from: `paper/figs/fig01.pdf`–`fig12.pdf`, and as `paper-sn/Fig1.pdf`–`Fig12.pdf` for the
Springer submission, which requires that naming in a flat directory. The scripts that drew
any of them are not in the archive — see `CODE_PROVENANCE.md`.

## `code/`

| File | Purpose |
|---|---|
| `experiment/notebooks/phase3_runner_AS_RUN.ipynb` | **the notebook that produced the archive** — generators, imputers, runner, analysis, figures |
| `experiment/notebooks/phase3_runner_5seed_variant_NOT_RUN.ipynb` | a 5-seed, 13-configuration variant that never completed a run |
| `experiment/notebooks/rev9_e1_e3a_e6_AS_RUN.ipynb` | **the notebook that produced E1, E3a and E6** — writes the `rev9/` modules, runs them sharded over two GPUs, then analyses |
| `experiment/rev9/` | those modules as files: `indicator_ablation.py` (the knock-out), `missingness.py`, `imputers.py`, `metrics.py`, `models.py`, `config.py`, `run.py`, `run_natural.py` (E5), `analysis.py`, `sanity.py` |
| `experiment/notebooks/e5_natural_missingness.ipynb` | **the notebook that produced E5** — embeds the nine `rev9/` modules verbatim via `%%writefile`, runs `run_natural.py`, analyses, exports. Cell 7 can also run E2, E3b and E4, which are registered in `config.py` and have never been run |
| `experiment/notebooks/build_e5_notebook.py` | regenerates that notebook from the `rev9/` sources, so the embedded copies cannot drift |
| `experiment/missingness.py` | Phase 3 cell 6's generators lifted verbatim, importable and testable |
| `experiment/README.md` | which notebook ran and how that was established; what is still missing |
| `analysis/reproduce_tables.py` | recomputes the published contrasts from the row-level results; `--verify` checks them against `data/tables/`, `--list` names the contrasts |
| `analysis/verify_predictions.py` | recomputes AUC, Brier and ECE from the stored probabilities and compares with the results CSV |
| `analysis/verify_generators.py` | checks the recovered generators are rate-matched; `--pilot` contrasts them with Phase 2b's |
| `analysis/verify_e1_tables.py` | parses the manuscript's Tables 4.3, D.1 and D.2 out of the LaTeX and checks all 168 printed values against `data/rev9/`, plus the knock-out call log and additivity |
| `analysis/audit_tables.py` | checks 502 values across ten manuscript tables against the released data |
| `analysis/audit_prose.py` | checks the 46 numeric claims made in the running text |
| `analysis/audit_natural_prose.py` | checks all 36 numbers Section 4.12 states against `results_natural/` — missing fractions, components, the leave-one-out range, both calibration slopes, the p-floors |
| `analysis/make_e5_table.py` | rebuilds the manuscript's E5 table and `E5_decomposition.csv` from the released results |
| `analysis/check_float_order.py` | confirms every float and equation in the manuscript is discussed before it appears |
| `pilot/` | the Phase 2b pilot notebook, which did not produce the published results — read `pilot/README.md` first |

`reproduce_tables.py` is an independent reimplementation of the analysis, written before
the original was recovered. Both are kept: `experiment/notebooks/` cell 13 is what actually
ran, and the reimplementation agreeing with it to 7e-13 is a check on both.

Run the analysis scripts from the repository root, or pass explicit paths. Run them with
`python3 -I` so the interpreter does not pick up modules from the working directory.

## `paper/` and `paper-sn/`

`paper/` is the working source and the one to edit: `main.tex`, `refs.bib` (65 entries),
`figs/`, `tables/` (19 table files, one per float), `scripts/order_check.py`, a `Makefile`
and a `README.md`. `make` builds `main.pdf` (37 pages); `make check` reports undefined
references, overfull boxes and the page count.

`paper-sn/` is the Springer Nature submission for *Data Mining and Knowledge Discovery*,
**generated** from `paper/main.tex` by `paper-sn/convert_to_springer.py`. Edits made there
are lost on the next conversion. It builds to 45 pages and ships a shorter abstract (240
words against the working draft's 414) to meet the journal's limit, all 19 tables inlined
into a single file, author–year citations, and four tables set landscape rather than scaled.
`paper-sn/README.md` covers the build, the flat-zip requirement that the bibliography style
depends on, and the current compliance state.
