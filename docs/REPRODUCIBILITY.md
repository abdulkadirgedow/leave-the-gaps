# What was verified

Five checks run against the committed artefacts. All are scripts in this
repository, so a reader can repeat them rather than take this page's word.

## 1. The published contrasts recompute from the row-level results

```bash
python3 -I code/analysis/reproduce_tables.py --verify --metric auc
python3 -I code/analysis/reproduce_tables.py --verify --metric ece10
python3 -I code/analysis/reproduce_tables.py --verify --metric brier
```

`reproduce_tables.py` rebuilds, from `data/phase3_results.csv` alone, the dataset-level
paired contrast for each comparison the paper reports: the paired mean and median over 18
datasets, the 10,000-replicate cluster bootstrap interval resampling whole datasets, the
exact two-sided Wilcoxon signed-rank test, the Holm adjustment over each eight-cell
hypothesis family, and the DerSimonian–Laird random-effects summary. It then compares each
cell with the shipped table.

| Metric | Contrasts compared | Largest relative difference |
|---|---|---|
| AUC | 17 | 5.8e-13 |
| ECE (10 bins) | 9 | 6.8e-13 |
| Brier | 14 | 3.5e-13 |

Across all 40 contrast-metric combinations, every exact quantity — cell means, medians,
dataset win counts, Wilcoxon p-values and Holm-adjusted p-values — agrees to within
7e-13, which is floating-point summation order, not disagreement. Bootstrap interval
endpoints agree to within 4% of the interval width, as expected from an independent draw
of 10,000 resamples.

This covers the tables behind the paper's primary result, the pathway family, the
secondary contrasts and both calibration families.

## 2. The archived predictions reproduce the published metrics

```bash
python3 -I code/analysis/verify_predictions.py --all
```

For each of the 1,296 prediction files, this recomputes AUC, Brier score and 10-bin
expected calibration error from the stored probabilities and compares them with the
matching row of `phase3_results.csv`. All 12,960 predictor x pathway evaluations were
checked.

| Metric | Largest absolute difference |
|---|---|
| Brier | 9.3e-08 |
| ECE (10 bins) | 8.6e-08 |
| AUC | 1.3e-02, in 185 of 12,960 evaluations |

Brier and ECE agree everywhere to 1e-7, which is float32 storage precision. The
probabilities in `predictions/` are therefore the ones the published metrics were computed
from.

### The AUC divergence, and why it is benign

185 evaluations differ on AUC alone. Every one of them is `logreg__mice`, and every one
also agrees on Brier and ECE to 1e-7.

The cause is storage precision interacting with a rank statistic. Predictions are archived
as float32. Logistic regression on MICE-imputed data produces probabilities that saturate
towards 0 and 1 — on `pc4` at MAR 0.3, 56 of 438 values collapse to duplicates under
float32 rounding, where TabPFN's probabilities produce no duplicates at all. AUC is
rank-based, so each tie contributes 0.5 instead of 1.0 and the value moves; Brier and ECE
average over the probability scale and barely notice. No other predictor is affected,
because no other predictor saturates.

The script separates this case explicitly, reporting it as `float32 ties` rather than as a
mismatch, and only flags a genuine disagreement when a metric differs without that
explanation.

### The one genuine discrepancy

One evaluation does not fit the tie account:

```
qsar-biodeg__train_test__MAR__0.1__1.npz : logreg__mice
  published  AUC 0.903850
  recomputed AUC 0.904094   (difference 2.4e-04)
  Brier agrees to 1.1e-10, and the array carries no ties at all
```

float32 rounding is monotonic: it can create ties but can never invert an order. With zero
ties in this array, rounding cannot change its AUC. So the predictions that were scored
and the predictions that were saved differ very slightly for this one evaluation — by
enough to swap about five adjacent rank pairs, while leaving Brier identical to 1e-10.
MICE is stochastic, and the most likely explanation is that the imputation was re-drawn
between scoring and saving for this cell, plausibly at a checkpoint or resume boundary in
the runner. Without the runner, this cannot be confirmed.

Its reach was measured rather than assumed. Rebuilding the entire AUC column from the
predictions and recomputing the affected contrasts gives:

| Contrast | Largest shift in a cell mean | Sign | Significance |
|---|---|---|---|
| Built-in vs external mean (primary) | 1.4e-17 | unchanged | unchanged |
| TabPFN-3 MICE vs logistic regression MICE | 2.5e-04 | unchanged | unchanged |
| Built-in vs logistic regression MICE | 2.5e-04 | unchanged | unchanged |

The paper's primary result does not involve logistic regression and is untouched. The two
contrasts that do involve it move by at most 2.5e-04, in the fourth decimal place of
values reported to four decimals, with every sign and every Holm verdict unchanged. No
reported conclusion depends on it.

## 3. The recovered generators are rate-matched

```bash
python3 -I code/analysis/verify_generators.py --pilot
```

The paper's central methodological fix over the Phase 2b pilot is that every mechanism's
realised missingness equals its nominal rate, achieved by solving each feature's logistic
intercept by bisection. This exercises `code/experiment/missingness.py`, lifted verbatim
from the recovered runner, on synthetic matrices at each dataset's true row and column
counts — the 18 feature matrices are OpenML's and are not redistributed here, and
calibration is a property of the generator rather than of any particular data.

| Mechanism | Nominal | Realised | Deviation | Real run's range |
|---|---|---|---|---|
| MCAR | 0.30 | 0.3000 | 0.0000 | 0.2775–0.3278 |
| MAR | 0.30 | 0.3005 | 0.0005 | 0.2882–0.3219 |
| MNAR | 0.30 | 0.3004 | 0.0004 | 0.2578–0.3150 |
| MNAR2 | 0.30 | 0.3015 | 0.0015 | 0.2856–0.3194 |

Across all four mechanisms at all three rates the largest deviation is 0.0015, against the
runner's own assertion threshold of 0.02, and the ranges the real run produced bracket the
nominal rates.

Run on the same dataset shapes, the Phase 2b MAR generator realises 0.0530, 0.1581 and
0.2631 against nominal rates of 0.10, 0.30 and 0.50 — a constant ratio of 0.53. That is
the "realised rate about half the nominal one" the paper reports, reproduced directly, and
it is the evidence that the recovered code is the published version and the pilot is not.

## 4. The manuscript's E1, E3a and E6 tables

```bash
python3 -I code/analysis/verify_e1_tables.py
```

This parses the published values straight out of `paper/tables/*.tex` — so the comparison
is against what the paper prints, not a transcription — and checks them against
`data/rev9/analysis_out/`.

| Table | Values compared | Agree |
|---|---|---|
| 4.3, the decomposition | 80 | 80 |
| D.1, split sensitivity and heterogeneity | 56 | 56 |
| D.2, influence | 32 + 8 dataset names | 32 + 8 |

It also audits the run itself:

- **19,440 E1 evaluations** over three arms, five splits, eighteen datasets, four
  mechanisms, three rates and two scenarios — the design the paper claims.
- **The knock-out provably fired.** The runner logged a per-row `ko_calls` counter. All
  6,480 knock-out rows have `ko_calls > 0`; all 12,960 built-in and mean rows have zero.
  A knock-out row with no calls would mean the ablation silently did nothing and the arm
  was really a second built-in arm; a non-knock-out row with calls would mean it leaked.
  Neither occurs.
- **Additivity is exact**: recomputed from the row-level results, the largest residual of
  total − (indicator + fill) is 0.0e+00.

### Four corrected values

Four of the 168 printed values disagreed with the results by exactly one unit in the last
printed place, each rounding the magnitude away from zero where the data rounds it down:

| Cell | Quantity | Data | Was printed | Now |
|---|---|---|---|---|
| Test-only MNAR | fill-value CI lower | −0.0024536 | −0.003 | −0.002 |
| Train-and-test MCAR | fill-value CI lower | 0.0014809 | 0.002 | 0.001 |
| Train-and-test MNAR | total | 0.0124714 | 0.013 | 0.012 |
| Train-and-test MNAR | fill-value CI upper | 0.0004694 | 0.001 | 0.000 |

The total is the explicable one: 0.013 is the sum of the *rounded* components
(0.014 + (−0.001)), not the rounded total of 0.012471. None of the four changes a sign, a
significance verdict, or whether an interval excludes zero — but a reader who runs the
released code would get 0.012 where the table said 0.013, so all four have been corrected
in `paper/tables/tab08_decomp.tex`.

## 5. The manuscript's internal ordering

```bash
cd paper && make          # main.pdf is committed, but main.aux is not
cd .. && python3 -I code/analysis/check_float_order.py paper/main.pdf paper/main.aux
```

Reads exact text coordinates from the compiled PDF with PyMuPDF and confirms every table,
figure and equation is mentioned in the prose before it appears. `pdftotext` layout mode
mis-orders pages containing vector figures and is not reliable for this; the coordinate
approach is. Re-run it after any edit that moves text or floats.

## What is not verified

The twelve manuscript figures are unverified as to provenance:
cell 13 of the Phase 3 runner draws `Fig2_gap_vs_rate`, `Fig3_forest` and
`Fig7_factorial_heatmap`, the three PNGs in `figures/run/`; rev9's `analysis.py` draws
none. The twelve figures in `figures/paper/` were therefore drawn separately by code that
is not archived. Their *content* is checkable against the tables and predictions they
plot; their generating code is not.
