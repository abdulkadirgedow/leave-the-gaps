# Leave the Gaps

Code and data for ***Leave the Gaps: Deployment-Time Missingness and the Hidden Cost of
Imputation in Tabular Foundation Models*.**

Tabular models are developed on curated, nearly complete tables and deployed on records
with missing values, yet missing-value handling is almost always evaluated with
development and deployment data masked together. Holding one predictor fixed and varying
only the missing-value pathway across 18 datasets, four mechanisms and three rates, we
find that the convention hides most of the effect it exists to measure, and we identify
the component of the model that carries the difference.

**[EVIDENCE.md](EVIDENCE.md) maps every claim in the paper to the file that produces it
and the script that re-derives it.** Start there if you are checking the paper.

## Check it yourself

```bash
pip install -r requirements.txt

python3 check_release.py                        # every promised artefact present?
python3 -I code/analysis/verify_e1_tables.py    # tables + run integrity
python3 -I code/analysis/audit_tables.py        # published tables vs data
python3 -I code/analysis/audit_prose.py         # 46 numbers quoted in the text
python3 -I code/analysis/verify_predictions.py  # metrics recomputed from predictions
python3 -I code/analysis/verify_generators.py   # realised missingness rates
python3 -I code/analysis/reproduce_tables.py    # the statistical analysis end to end
```

None of these needs a GPU. They read the released data and compare it with the published
numbers. Current status: 35 of 35 artefacts present, 46 of 46 prose numbers agree,
decomposition additivity residual exactly 0, independent re-derivation agrees to 7e-13.

## Layout

```
code/experiment/
  missingness.py         the ORIGINAL run's generators             § 3.3
  rev9/                  the revision's re-implementation, which § 3.7 describes
    config.py              datasets, mechanisms, rates, arms, seeds
    missingness.py         the four rate-matched generators        § 3.3
    imputers.py            mean, MICE-style, MissForest-style      § 3.6
    indicator_ablation.py  the indicator knock-out                 § 3.7
    models.py              predictor construction
    metrics.py             AUC, Brier, ECE at five binnings        § 3.8
    run.py                 runner for E1, E3a, E6
    run_natural.py         runner for E5
    sanity.py              checks the knock-out fires on real data
    analysis.py            inference as run for E1/E3a/E6          § 3.9

code/analysis/       verification, all runnable without a GPU
  reproduce_tables.py    the statistical analysis, re-derived      § 3.9
  make_e5_table.py       Table 10                                  § 4.12
  verify_*.py            independent checks of tables, predictions, generators
  audit_*.py             published numbers vs released data

code/notebooks/      the runs exactly as executed on Kaggle
code/pilot/          the pilot run referred to in § 3.3

data/                archive root; Appendix E's paths resolve under here
  phase3_results.csv           one row per evaluation, original run
  environment.json             the environment record of § 3.11
  implementation_diagnostics.json   the pathway audit of § 3.1
  tables/                      generated statistical tables, original run
  splits/                      the 18 train–test split indices
  preds/                       row-level predictions, original run      (1,296 files)
  rev9/results/                E1, E3a, E6 shards
  rev9/results/preds/          row-level predictions, revision          (8,424 files)
  rev9/analysis_out/           generated statistical tables, revision
  rev9/results_natural/        E5 raw evaluations and decomposition

paper/tables/        the generated LaTeX tables, as printed in the paper; the
                     verification scripts parse these and compare them with data/

paper/tables/        the generated LaTeX tables as printed in the paper; the
                     verification scripts parse these and compare them with data/

docs/                CODE_PROVENANCE, REPRODUCIBILITY, MANIFEST, RESULTS
```

## Reproducing the experiments

Needs a GPU, OpenML access and a TabPFN API token. The published run used two NVIDIA T4
GPUs: 6.82 hours for the original run, 11.8 for the revision experiments.

```bash
cd code/experiment/rev9
python run.py --exp E1  --out results     # decomposition,           19,440 evaluations
python run.py --exp E3a --out results     # TabPFN-2.5 replication,   3,888
python run.py --exp E6  --out results     # XGBoost masked training,  1,944
python run_natural.py   --out results     # naturally incomplete,       350
python analysis.py --res results --out analysis_out
```

Versions in `requirements.txt` are pinned to the published environment. On different
versions a difference between arms cannot be told apart from a difference between
libraries.

## Honest limits

`EVIDENCE.md` lists three in full: the knock-out counter was not written on the control
arms and so proves less than it appears to; the original figure-drawing code was never
preserved; and the statistical analysis is a reconstruction that agrees with the shipped
tables to 7e-13 rather than the original script. The paper states all three.

## Licence

MIT for the code. The datasets are public on OpenML under their own licences and are not
redistributed; `data/splits/` holds row indices only.

## Citation

See `CITATION.cff`.
