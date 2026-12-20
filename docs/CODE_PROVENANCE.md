# Where this code came from

Short version: the September 2026 run exported its results thoroughly and its source not at
all. Most of the source was later recovered from Kaggle. One piece never was. This note says
which is which, so a reader knows what is original, what was recovered, what was
reconstructed, and what is simply gone.

It replaces an earlier note called `MISSING_CODE.md`, written when the gap was still open.

## Status by experiment

| Experiment | Code | Results | Provenance |
|---|---|---|---|
| Phase 3 (the 12,960-evaluation main run) | present | present | recovered from Kaggle |
| E1 — indicator knock-out, additive decomposition | present | present | recovered from Kaggle (rev9 notebook) |
| E3a — TabPFN-2.5 replication | present | present | recovered from Kaggle (rev9 notebook) |
| E6 — masked-training XGBoost | present | present | recovered from Kaggle (rev9 notebook) |
| E5 — naturally incomplete datasets | present | present | written in rev9, run 2026-11-25 |
| E2, E3b, E4 | present | never run | registered in `config.py`, no results exist |
| Statistical analysis | **reconstructed** | n/a | see below |
| The twelve manuscript figures | **gone** | figures present | original code never preserved and not reconstructed; see below |

## The one real gap: figure code

The scripts that drew Figures 1–12 were never preserved. The figures themselves appear only in the
manuscript, which is not part of this repository, but every quantity they display is in the
released tables and predictions, so their content is checkable. The exact renderings are
not reproducible.

A warning about `code/figures/` in the working repository, which is **not** part of this
release. That directory draws an *alternative* set of twelve plots from the released data.
It is not a regeneration of the manuscript figures: its figure 2 shows realised-rate
diagnostics where the manuscript's figure 2 shows masking probability and the distribution
of observed values, and its figure 7 has two panels where the manuscript's has four,
dropping the TabPFN-2.5 panels that Section 4.5 and the caption both cite. Substituting it
would leave captions describing figures that are not there. It is excluded for that reason,
and the paper's statement that the figure code was not preserved remains true.

This matters for one practical reason. Springer prefers Helvetica or Arial lettering at
8–12 pt and 600 dpi for combination art; the figures use serif lettering, letter at roughly
5.5–6 pt in Figures 7 and 11 as placed, and sit at 337–444 dpi. If production asks for any of
that, the figures must be redrawn from scratch. The paper's availability statement excludes
the figure code explicitly rather than implying it is there.

## Reconstructed, not recovered

`code/analysis/reproduce_tables.py` recomputes the dataset-level paired contrasts, cluster
bootstrap, Wilcoxon tests, Holm correction and DerSimonian–Laird summaries. It agrees with
every shipped table to within 7e-13 (`REPRODUCIBILITY.md` has the detail).

That agreement is strong evidence the reconstruction matches the original method. It is not
the original script, and it should not be described as one. The distinction matters because a
reconstruction that agrees to 7e-13 could still differ in some respect the published tables
happen not to expose.

## What was searched, and where it was found

Kept because it saves repeating the search.

Four archives were checked and contain no source file of any kind — 14,720 files, no `.py`,
no `.ipynb`, no `.sh`:

- `phase3_export.zip`, in two copies with identical file lists. Results, tables, splits,
  predictions, environment record. No source.
- `tierb_cpu.zip`, `tierb_gpu.zip`, `tierc_gpu.zip` — **a different study**: 11,264 result
  rows and 13,180 prediction files on reject inference under selective labelling in credit
  scoring (IPW, fuzzy augmentation, self-learning, Heckman, parcelling, across australian,
  german, gmsc, hmeq, home_credit, lending_club, polish, taiwan, taiwan_bankruptcy). Zero
  dataset overlap with the 18 analysed here.

The lead that worked: every config in those archives writes to `/kaggle/working/`, and
Phase 3's `environment.json` records a Tesla T4 on CUDA 12.8, which fits Kaggle's free GPU
tier. Kaggle retains notebook version history even after the editor contents are replaced.
Three notebooks came back that way — two Phase 3 notebooks, then the rev9 notebook carrying
E1, E3a and E6. `code/experiment/README.md` sets out which notebook produced what.

The only piece of original experiment code that did *not* come from that search is
`code/pilot/Phase2b_BiggerN_TFM_Missingness.ipynb`, which is the wrong run — see
`code/pilot/README.md`.

## What none of this affects

The published numbers. Every table reproduces from the archived predictions and row-level
metrics; the one discrepancy found across 12,960 evaluations shifts a secondary baseline's
cell mean by 2.5e-4 without changing a sign or a significance verdict. The gap was always
about what a reader can *re-run*, never about whether the results are right.
