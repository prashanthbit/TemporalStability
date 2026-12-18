# States, Not Traits — code and results

Code and results for the paper *States, Not Traits? An Audit of the Temporal Stability of Behaviour-Derived Learning-Style Indicators in Virtual Learning Environments* (IJIES, revision 1; submitted as *States, Not Traits: Construct Validity and Temporal Stability of Behaviour-Derived Learning-Style Indicators in Virtual Learning Environments*).

The paper audits automatic learning-style detection on the Open University Learning
Analytics Dataset (OULAD) and reports three findings: one Felder–Silverman dimension is
supported by 161 clicks in the whole dataset, a second yields a label whose majority class
alone scores 98.9% accuracy, and under a temporal split no
clustering-then-classification pipeline tested beats a naive persistence rule. This repository is what those claims
rest on.

## Verify the paper's numbers in under a minute

No dataset download, no model training, no GPU:

```bash
pip install pandas && python verify.py
```

`verify.py` reads only the result files committed in `results/`.

**The revised article.** [`results/reported_numbers.csv`](results/reported_numbers.csv) lists 541
numbers as they are printed in the article, each with the result file, row and column it comes
from. `verify.py` looks each one up, rounds it to the printed number of decimals and compares:

| Part of the article | Numbers |
|---|---|
| Table 2 (weekly movement of the indicators) | 16 |
| Table 3 (schedule adjustment and event support, with its caption) | 39 |
| Table 4 (forecasting the next week) | 69 |
| Table 5 (design ladder) | 60 |
| Table 6 (outcomes at a fixed decision point) | 42 |
| Numbers quoted in the abstract, the text and Figure 1 | 315 |

Table 1 is from the cited literature. Differences and ranges that the text works out from table
cells are not listed separately. `python verify.py --list` prints every number next to its source.

**The submitted version.** Six further checks compare `results/paper_numbers.json`, the number file
of the submitted version, with the original pipeline output, as in version 1.0.

Expected output: `12 of 12 checks passed`, and a SHA-256 manifest of `results/`.

**File paths.** The article gives some paths as `code/results/...`. `code/` is the root of this
repository, so `code/results/revision1/canonical/table4_main.csv` is
`results/revision1/canonical/table4_main.csv` here.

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

## Revision 1 (version 1.1.0): corrected re-run and new analyses

Version 1.1.0 accompanies the revised manuscript ("States, Not Traits? An Audit of the
Temporal Stability of Behaviour-Derived Learning-Style Indicators in Virtual Learning
Environments"). It fixes two feature-processing errors and adds new analyses. Everything is in `revision1/` (code) and `results/revision1/` (outputs).

**The two corrections** (`revision1/canon_common.py`):

1. Standardisation is computed in double precision. A column that is constant over all
   training rows is dropped. A column that is constant within one module's training rows
   is set to zero for that module. Before the fix, module GGG's 2014 test rows got z-scores
   of 240–1,900.
2. `delta__week_norm` is removed. It is a rounding artefact of a quantity that should be
   constant.

**Which result file feeds which part of the revised paper:**

| Revised paper element | Result file (under `results/revision1/`) | Script |
|---|---|---|
| Main results and all-metrics tables | `canonical/table4_main.csv` | `canon_tabular.py`, `canon_temporal.py`, `canon_analyse.py` |
| Significance text, Holm adjustment | `canonical/tests_primary.csv`, `tests_vs_persistence.csv`, `tests_seq_vs_nonseq.csv` | `canon_analyse.py`, `canon_primary_tests.py` |
| Per-presentation table (Appendix) | `canonical/block_scores_seed_avg.csv` | `canon_analyse.py` |
| visual_verbal per-class table | `canonical/per_class_pooled.csv` | `canon_analyse.py` |
| Feature-family ablation | `canonical/ablation_table.csv`, `ablation_excluded_columns.json` | `canon_analyse.py` |
| SHAP table and figure | `canonical/shap/` | `canon_shap.py` |
| Stability figure and method-comparison figure | `canonical/fig1_*.png`, `fig2_*.png` | `canon_figures.py` |
| Robustness (label definitions, nulls, first-8-weeks check) | `canonical/robust/` | `canon_robust.py`, `canon_robust_tables.py` |
| Clustering cost | `canonical/cluster_cost/` | `canon_cluster_cost.py` |
| Schedule adjustment and event support | `A_*.csv` | `a_stability_adjusted.py` |
| Design ladder | `B_*.csv` | `b_design_ladder.py` |
| Transparent baselines | `C_*.csv` | `c_transparent_baselines.py` |
| Outcomes at a fixed decision point, absolute fit | `D_*.csv` | `d_outcomes_decision_point.py`, `d_rq4_fit.py` |
| Leave-module-out | `E_*.csv` | `e_leave_module_out.py` |
| LaTeX of every revised table | `tex/` | `tex_tables.py`, `tex_tables_canon.py` |

The supplementary material of the article (Tables S1-S17, Figure S1, Notes 1-4) is
`results/supplement/supplementary-material.pdf`.

`results/revision1/canonical/CANONICAL.md` lists every corrected number next to the
submitted one. `results/revision1/REPORT.md` describes the new analyses.

**To reproduce** (data as above; about 6 hours on a 10-core laptop, CPU only):

```bash
make revision1        # or: make all   (original pipeline + EPM replication + revision 1)
```

`PY=python` tells the shell runners which interpreter to use; by default they look for
`./.venv/bin/python`.

## Where each element of the submitted version comes from

Table and figure numbers in this section are those of the submitted version. For the revised
article, see the table above.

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
| **Every number in the submitted manuscript** | `python make_paper_numbers.py` | `results/paper_numbers.json` |

The full maps, including intermediate tables not quoted in the paper, are in
[docs/PIPELINE.md](docs/PIPELINE.md).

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
verify.py                 checks the printed numbers against results/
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
results/                  every table and figure the paper draws on
docs/                     data instructions and the pipeline reference
```

## Reproducibility notes

- **Seeds.** One global seed (`SEED = 20260928` in `config.py`); per-run seeds are derived
  as `SEED + run index`. Every model is run with five seeds and the paper reports
  mean ± standard deviation. The five seeds are recorded in
  `results/paper_numbers.json` under `_provenance.seeds`.
- **Versions.** `requirements.txt` is pinned, and `_provenance.software` records the exact
  versions used for the committed results.
- **Subsampling.** The clustering pipelines fit the clustering on 5,000 training instances and
  the SVM on 10,000. Density-peak clustering needs a dense distance matrix (165 GB for the
  full training set). Spectral clustering uses a sparse graph, but a full-size fit is
  estimated at about 10 hours or more per seed. On validation, larger subsamples change
  macro-F1 by -0.004 to +0.009; see `results/revision1/canonical/cluster_cost/`.
- **Known limitations** are listed under `known_issues` in `results/paper_numbers.json` and
  in the paper's Limitations section.

## Data

OULAD is public under CC BY 4.0 and is **not** redistributed here; the EPM replication
dataset comes from the UCI repository. [docs/DATA.md](docs/DATA.md) has the sources,
the expected file layout and the row counts to check against.

## Licence and citation

Code is released under the MIT Licence ([LICENSE](LICENSE)). `results/` is released under
CC BY 4.0. See [CITATION.cff](CITATION.cff).
