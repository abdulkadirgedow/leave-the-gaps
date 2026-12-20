# The Phase 2b pilot — not the published experiment

`Phase2b_BiggerN_TFM_Missingness.ipynb` is the only original experiment code recovered from
this project. **It did not produce any number in the paper.** It is the earlier pilot, and
the paper discusses it as a design lesson rather than as evidence.

It is kept here because the pilot is referenced in the manuscript and because a reader
tracing the study's development may want it. Do not cite it as the experiment code, and do
not run it expecting the published results.

## How it differs from the published run

| | Pilot (this notebook) | Published Phase 3 |
|---|---|---|
| Mechanisms | MCAR, MAR, MNAR | MCAR, MAR, MNAR, **MNAR2** |
| MAR construction | half the columns always observed (`n_cols // 2`) | 25% always observed (`MAR_OBS_FRACTION = 0.25`) |
| Rate calibration | rescale probabilities by `rate / prob.mean()`, then clip | intercept calibrated per feature by **bisection** |
| Logit slope | not parameterised | `BETA = 1.0` |
| Realised vs nominal rate | about half the nominal rate | calibrated to target; see `data/tables/T3_realised_missingness.csv` |

The rate-matching difference is the substantive one. Because the pilot's MAR generator
rescales by the mean and then clips, its realised rate came out at roughly half the nominal
one, so a comparison across mechanisms at "the same rate" was not actually at the same
rate. The paper says so directly, and reports that run only qualitatively.

The published generators fix this by solving for each feature's intercept so that the
realised rate matches the target, which is what makes the mechanisms comparable and the
rate a controlled factor rather than a label. That code was recovered and is in
`code/experiment/missingness.py`; `code/analysis/verify_generators.py` confirms it is
rate-matched, which is the property that distinguishes it from the pilot's. See
`docs/CODE_PROVENANCE.md` for what was recovered and what was not.

## Contents

14 cells, 13 of them code: dependency installation, authentication, imports and seeding,
the dataset list, the missingness injectors, model wrappers, an ECE implementation, the
main experiment loop with checkpointing, Wilcoxon tests, plots, an auto-generated summary
and an export step.

The ECE implementation, the model wrappers and the checkpointing loop are structurally
close to what Phase 3 would have needed, so the notebook is a reasonable starting point if
the Phase 3 code is being rebuilt rather than recovered. The generators are not — they are
the part that changed.
