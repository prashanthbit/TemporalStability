# Revision-1 analyses

All commands run from the repository root. Outputs go to `results/revision1/` only. Seeds: new XGBoost fits use 20260928, 20260929, 20260930; paper models are
scored from their saved 5-seed test predictions (`data/processed/preds/`).

| Analysis | Command | Outputs | Wall-clock (10 cores) |
|---|---|---|---|
| A stability after module x presentation x week adjustment, by event support | `.venv/bin/python revision1/a_stability_adjusted.py` | `A_stability_adjusted.csv`, `A_change_rates.csv` | ~20 s |
| B one-factor design ladder (target x split x features) | `.venv/bin/python revision1/b_design_ladder.py` (or per target: `--targets sequential_global`), then `--summarise` (smoke: `--smoke`) | `B_design_ladder_runs.csv`, `B_design_ladder_summary.csv`, `B_design_ladder_log.json` | ~1.5-2 h (72 XGBoost fits; slower when run alongside C/E) |
| C transparent baselines, per-presentation effects, Holm family | `.venv/bin/python revision1/c_transparent_baselines.py` | `C_baselines_runs.csv`, `C_baselines_summary.csv`, `C_block_scores.csv`, `C_block_diff_vs_persistence.csv`, `C_tests_vs_persistence_holm.csv` | ~15 min |
| D outcomes at a fixed decision point; RQ4 with clustered SEs | `.venv/bin/python revision1/d_outcomes_decision_point.py 1`, then (after C) `... 2` | `D_decision_point_auc.csv`, `D_decision_point_delta_auc.csv`, `D_decision_point_cohort.json`, `D_rq4_cluster_robust.csv`, `D_rq4_aggregation_note.json` | ~25 min (bootstrap loop) |
| D4 absolute / incremental fit of the paper's RQ4 logistic models | `.venv/bin/python revision1/d_rq4_fit.py` | `D_rq4_fit.csv` | ~1 min |
| E leave-module-out | `.venv/bin/python revision1/e_leave_module_out.py` | `E_leave_module_out_runs.csv`, `E_leave_module_out_summary.csv` | ~30 min |
| Report | `.venv/bin/python revision1/make_report.py` | `REPORT.md` | seconds |

Run order: A, C, then B / D / E (D part 2 needs C's refitted XGBoost predictions in
`results/revision1/preds/`).

The feature fixes live in `common.fix_task` / `common.standardise_with`:
float64 z-scoring within module with training-constant columns zeroed, and
`delta__week_norm` dropped.

Shared helpers are in `revision1/common.py` (reuses `dataset.load_task`, the
`run_tabular.py` XGBoost settings and `harness.metrics`).
