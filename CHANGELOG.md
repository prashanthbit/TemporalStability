# Changelog

## 1.1.0 — revision 1

- Fixed: standardisation is now computed in double precision, with constant-column
  handling over all training rows and within each module (module GGG test rows had
  received z-scores of 240–1,900).
- Fixed: removed the `delta__week_norm` input (a rounding artefact).
- Changed: every "best model" is now chosen on validation macro-F1, never on test data.
  Tests against persistence are Holm-adjusted.
- Added: corrected re-run of every model, SHAP, ablation and robustness analysis
  (`revision1/canon_*.py`, `results/revision1/canonical/`).
- Added: schedule-adjusted stability, design ladder, transparent baselines,
  fixed-decision-point outcome test, absolute model fit and leave-module-out analysis
  (`revision1/a_*.py` to `e_*.py`).
- Added: `make epm` (EPM replication), now part of `make all`; clustering cost timings
  (`revision1/canon_cluster_cost.py`).
- Added: `make revision1` and `make all`.
- Changed: `make verify` now checks the numbers printed in the revised article
  (`results/reported_numbers.csv`) as well as those of the submitted version.

## 1.0.0 — submitted version

- Code and results as submitted.
