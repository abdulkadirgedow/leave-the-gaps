# Evidence for every claim in the paper

This file exists so a reader can check the paper against the data without reading any
code first. For each claim it names the artefact that produces it and the script that
re-derives it. Everything listed as verified was re-derived from the released data on
2026-12-19; the commands are below, and they run in a few minutes on a laptop.

Run everything at once:

```bash
pip install -r requirements.txt
python3 check_release.py                       # is every promised artefact here?
python3 -I code/analysis/verify_e1_tables.py   # tables 8, 13, 16, 17 and run integrity
python3 -I code/analysis/audit_tables.py       # tables A.1, B.1, C.1, D.1
python3 -I code/analysis/audit_prose.py        # 46 numbers quoted in the running text
python3 -I code/analysis/verify_predictions.py # every metric, recomputed from predictions
python3 -I code/analysis/verify_generators.py  # realised missingness rates
python3 -I code/analysis/reproduce_tables.py   # the statistical analysis, end to end
```

## Status summary

| Check | Result |
|---|---|
| Artefacts named in Appendix E | 35 of 35 present |
| Numbers quoted in the prose | 46 of 46 agree |
| Published tables vs data | all agree, worst discrepancy 5e-05 |
| Metrics recomputed from row-level predictions | agree to 1e-06 |
| Decomposition additivity (Eq. 3) | residual exactly 0 |
| Statistical analysis re-derived independently | agrees to 7e-13 |
| Evaluation counts | all match (see below) |

## Counts the paper asserts

| Claim | Where | Verified |
|---|---|---|
| 12,960 predictor-condition evaluations, none failed | § 3.6 | 12,960, zero failures |
| 19,440 evaluations (E1) | § 3.7 | 19,440 |
| 3,888 evaluations (E3a) | § 3.7 | 3,888 |
| 1,944 evaluations (E6) | § 3.7 | 1,944 |
| 350 evaluations (E5) | § 4.12 | 350 |
| 25,272 revision evaluations, none failed | § 3.7 | 25,272, zero failures |
| 22,462 XGBoost splits audited, none default left | Table 2 | 22,462, fraction 0.000 |
| 18 datasets, 35,774 instances | Table 4 | 18, 35,774 |
| 8,424 prediction archives (revision) | Appendix E | 8,424 |
| 6.82 h original run, 11.8 h revision | § 3.11 | 6.82 h, 11.76 h |

## Headline results and where they come from

| Claim | Artefact | Script |
|---|---|---|
| Built-in beats mean imputation in all 8 cells | `data/tables/T5_primary_builtin_vs_mean.csv` | `audit_tables.py` |
| +0.038 to +0.054 (test-only), +0.006 to +0.016 (train-and-test) | same | `audit_prose.py` |
| Advantage by rate: +0.018, +0.044, +0.068 | `data/tables/T5b_primary_by_rate.csv` | `audit_prose.py` |
| Indicator carries 84% (test-only), 93% (train-and-test) | `data/rev9/analysis_out/E1_decomposition.csv` | `verify_e1_tables.py` |
| 92% in TabPFN-2.5 | `data/rev9/analysis_out/E3a_contrasts.csv` | `audit_prose.py` |
| Decomposition is exactly additive | same | `verify_e1_tables.py` (residual 0) |
| XGBoost native routing ≡ +∞ on every split | `data/tables/T4_xgboost_default_direction.csv` | `audit_tables.py` |
| External indicators change nothing in test-only | `data/tables/T9_secondary_contrasts.csv` | `audit_prose.py` |
| Calibration: built-in best Brier in all 8 cells | `data/tables/T7_calibration_contrasts.csv` | `audit_prose.py` |
| Shift–penalty association | `data/tables/T8_shift_vs_penalty.csv` | `audit_tables.py` |
| Natural-data decomposition (Table 10) | `data/rev9/results_natural/E5_natural.csv` | `make_e5_table.py` |
| Realised rates within 0.4 pp of target | `data/tables/T3_realised_missingness.csv` | `verify_generators.py` |

## Claims whose evidence is incomplete, and why

Three. All three are stated as limits in the paper itself; none is hidden.

**1. The knock-out counter proves less than it looks.** Section 3.7 says every knock-out
evaluation logged that the patch fired, and that is true: the counter is 8 on all 6,480
knock-out rows. But the runner never wrote the field on the control arms, so it is `NaN`
on all 12,960 of them. A check of the form `(control.ko_calls > 0).sum() == 0` passes
regardless, because `NaN > 0` is `False` — an earlier version of `verify_e1_tables.py`
did exactly that and printed "ok". It now reports those rows as **UNPROVEN** instead.

What this does and does not mean: the patch is *known* to have fired where it should; it
is *not demonstrated* to have stayed off the control arms. A leaked patch would shrink
the measured indicator effect rather than inflate it, so the published direction does not
depend on it. Re-running E1 with the counter logged on every arm would close this.

**2. The figure-drawing code was never preserved.** The twelve figures in the manuscript
cannot be regenerated from this repository. Everything they display is in `data/`, so the
content is checkable, but the exact renderings are not reproducible. The paper's Code
availability statement says this rather than implying otherwise.

The repository from which this release was cut contains a `code/figures/` directory. It
is **not** included here and must not be mistaken for the missing code: it draws a
*different* set of twelve plots. Its figure 2 shows realised-rate diagnostics where the
manuscript's shows masking probability and the distribution of observed values, and its
figure 7 has two panels where the manuscript's has four, omitting the TabPFN-2.5 panels
that Section 4.5 and the caption both cite.

**3. The statistical analysis is a reconstruction.** The original analysis script was not
preserved. `code/analysis/reproduce_tables.py` re-derives every published contrast and
agrees with the shipped tables to 7e-13. That is strong evidence it matches the original
method; it is not the original artefact, and `docs/CODE_PROVENANCE.md` says so.

## Experiments registered but never run

`code/experiment/config.py` registers **E2**, **E3b** and **E4**. No results exist for
them and the paper claims none. They are left in the configuration because removing them
would misrepresent what the configuration was at run time. There is no code in this
repository for any experiment the paper does not report.

## What is deliberately not here

- **The manuscript source.** Copyright passes to the publisher; this repository is code
  and data.
- **`code/figures/`.** See point 2 above.
- **The datasets themselves.** Public on OpenML under their own licences. `data/splits/`
  holds row indices only; `data/tables/dataset_manifest.csv` gives every dataset and task
  identifier.
