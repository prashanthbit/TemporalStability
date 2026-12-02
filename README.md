# States, Not Traits — code and results

Code and results for the paper *States, Not Traits: Construct Validity and Temporal
Stability of Behaviour-Derived Learning-Style Indicators in Virtual Learning
Environments*.

The paper audits automatic learning-style detection on the Open University Learning
Analytics Dataset (OULAD) and reports three findings: one Felder–Silverman dimension is
supported by 161 clicks in the whole dataset, a second yields a label whose majority class
alone scores 98.9% accuracy, and under a temporal split a naive persistence rule beats
every clustering-then-classification pipeline tested. This repository is what those claims
rest on.

## Verify the paper's numbers in under a minute

No dataset download, no model training, no GPU:

```bash
pip install pandas && python verify.py
```

`verify.py` re-derives the paper's numbers from the raw pipeline output committed in
`results/` and compares them with `results/paper_numbers.json`, which is the only file the
manuscript quotes from. It checks:

| Check | What it confirms |
|---|---|
| Declared sources exist | all 45 files and scripts that `paper_numbers.json` names are present |
| **Table 4 — 160 cells** | every macro-F1, balanced accuracy, κ and accuracy cell matches `results/table_main.csv` |
| Table 3 | the class-change rates match `results/label_change_rates.csv` |
| Table 5 — 24 shares | the SHAP feature-group shares match `results/shap_groups_*.csv` and sum to 1 |
| Degenerate-label example | accuracy is never reported without macro-F1 and κ beside it |
| Seeds | the five fixed seeds are recorded in the provenance block |

Expected output: `6 of 6 checks passed`, and a SHA-256 manifest of `results/` so you can
confirm nothing was edited after the fact.

Then run the unit tests for the audit package:

```bash
pip install pytest && python -m pytest lsaudit/tests -q      # 24 tests
```

## Reproduce the results from scratch

Needs the data (see [docs/DATA.md](docs/DATA.md)) and about **4 hours** on a 10-core
laptop. CPU only.

```bash
pip install -r requirements.txt           # pinned; Python 3.9.6 was used throughout
# put the unzipped OULAD csv files in data/raw/ first

python build_weekly.py && python feasibility.py && python label_design.py
python dataset.py
./run_parallel.sh && ./run_all_temporal.sh && ./run_strict.sh && ./run_sensing_canonical.sh
./finalise.sh                             # aggregate.py, significance.py, paper_stats.py
python run_shap.py && python run_outcomes.py && python figures.py
python make_paper_numbers.py              # rewrites results/paper_numbers.json
```

`make_paper_numbers.py` reads only `results/`, so after a full run you can regenerate the
manuscript's number file and diff it against the committed one.

## Where each paper element comes from

| Paper element | Command | Output file |
|---|---|---|
| Table 1 (label source per study) | — | from the cited literature, no code |
| Table 2 (support per FSLSM dimension) | `python feasibility.py` | `results/feasibility_summary.json` |
| Table 3 (weekly movement of the indicators) | `python paper_stats.py`, `python figures.py` | `results/reliability.csv`, `results/label_change_rates.csv`, `results/transition_summary.csv` |
| Table 4 (forecasting the next week) | `./run_all_temporal.sh && python aggregate.py` | `results/table_main.csv` |
| Table 5 (SHAP feature-group shares) | `python run_shap.py` | `results/shap_groups_<index>.csv` |
| Figure 1 (stability trajectories) | `python figures.py` | `results/fig_stability_<index>.png` |
| Figure 2 (macro-F1 against persistence) | `python figures.py` | `results/fig_macro_f1_with_persistence.png` |
| Figure 3 (SHAP beeswarm) | `python run_shap.py` | `results/fig_shap_beeswarm_<index>.png` |
| Feature-family ablation | `./run_strict.sh && python aggregate.py` | `results/table_ablation_family.csv` |
| Significance tests quoted in the text | `python significance.py` | `results/significance_tests.csv` |
| RQ4 outcome analysis | `python run_outcomes.py` | `results/rq4_effect_sizes.csv`, `results/rq4_logistic_models.csv` |
| Supplement S1 (four label definitions) | `python mapping_variants.py`, `./run_mapping_robustness.sh`, `python table_mapping_robustness.py` | `results/table_mapping_robustness.csv` |
| Supplement S1.3 (permutation nulls) | `./run_robustness_extras.sh && python table_mapping_robustness.py` | `results/table_permutation_null.csv` |
| Supplement S2 (EPM replication) | `python epm_build.py && python epm_indices.py && python epm_forecast.py && python epm_report.py` | `results/table_epm_replication.csv` |
| **Every number in the manuscript** | `python make_paper_numbers.py` | `results/paper_numbers.json` |

The per-stage maps, including intermediate tables not quoted in the paper, are in
[docs/DEVELOPMENT-LOG.md](docs/DEVELOPMENT-LOG.md).

## The audit package

`lsaudit/` is the protocol as a reusable package, independent of this paper and of OULAD.
It needs only numpy, pandas and scikit-learn, and implements the four checks whose absence
explains most of the inflation reported in this literature:

| Module | Check |
|---|---|
| `lsaudit/baselines.py` | persistence and majority baselines, which a model must beat to mean anything |
| `lsaudit/leakage.py` | whether the label's own defining features reach the model's inputs |
| `lsaudit/splits.py` | learner-grouped temporal splits, so no learner appears on both sides |
| `lsaudit/degeneracy.py` | one-sided labels, where accuracy alone looks excellent at chance performance |
| `lsaudit/metrics.py` | macro-F1, balanced accuracy and κ reported together |

The 24 unit tests in `lsaudit/tests` exercise all four checks on synthetic data and need
no dataset, so they are the quickest way to see what the package does:

```bash
python -m pytest lsaudit/tests -q
python -m lsaudit.example_oulad           # worked example on OULAD: needs the processed
                                          # data, so run the pipeline below first
```

## Repository layout

```
verify.py                 independent check of the paper's numbers
config.py                 paths, the single global seed, the FSLSM activity-type mapping
build_weekly.py           10.7M OULAD interaction rows -> 1.2M student-weeks
feasibility.py            how much data stands behind each FSLSM dimension (Table 2)
label_design.py           bipolar indices and the tertile cut points
dataset.py                the modelling tensors, with the temporal split applied
run_*.sh / harness.py     the model runs: baselines, tabular, clustering, sequence
aggregate.py              collects the runs into results/table_main.csv
significance.py           block Wilcoxon and the learner-clustered bootstrap
run_shap.py               exact TreeSHAP, grouped into eight feature families
run_outcomes.py           RQ4: do the indicators predict final results?
figures.py                the paper's figures
make_paper_numbers.py     builds results/paper_numbers.json from results/
mapping_variants.py       robustness under four independent label definitions
epm_*.py                  replication on the UCI Educational Process Mining dataset
lsaudit/                  the reusable audit package and its 24 tests
results/                  173 files: every table, figure and log the paper draws on
docs/                     data instructions and the full development log
```

## Reproducibility notes

- **Seeds.** One global seed (`SEED = 20260928` in `config.py`); per-run seeds are derived
  as `SEED + run index`. Every model is run with five seeds and the paper reports
  mean ± standard deviation. The five seeds are recorded in
  `results/paper_numbers.json` under `_provenance.seeds`.
- **Versions.** `requirements.txt` is pinned, and `_provenance.software` records the exact
  versions used for the committed results.
- **Subsampling.** Spectral and density-peak clustering were fitted on 5,000-instance
  subsamples; full-scale fitting needs an estimated 165 GB pairwise matrix. The measured
  cost of that cap is about 0.005 macro-F1 — see `results/clustering_scaling.csv`.
- **Known limitations** are listed under `known_issues` in `results/paper_numbers.json` and
  in the paper's Limitations section, not buried here.

## Data

OULAD is public under CC BY 4.0 and is **not** redistributed here; the EPM replication
dataset comes from the UCI repository. [docs/DATA.md](docs/DATA.md) has the sources,
the expected file layout and the row counts to check against.

## Licence and citation

Code is released under the MIT Licence ([LICENSE](LICENSE)). `results/` is released under
CC BY 4.0. See [CITATION.cff](CITATION.cff).
