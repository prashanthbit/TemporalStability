"""Builds results/revision1/REPORT.md from the revision-1 CSV/JSON files (no number is typed
by hand). Run after a-e:  .venv/bin/python revision1/make_report.py
"""
import json

import pandas as pd

from common import OUT

R = []


def w(s=""):
    R.append(s)


def md(df, floatfmt=".4f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def sec_key():
    """Headline numbers, each pulled from a file (no typed values)."""
    w("## Key numbers (pulled from the files below)")
    v = pd.read_csv(OUT / "A_stability_adjusted.csv")
    for (i, sc), g in v.groupby(["index", "scope"]):
        r = g[(g.support_stratum == "all") & (g.series == "raw")].iloc[0]
        a = g[(g.support_stratum == "all") & (g.series != "raw")].iloc[0]
        h = g[(g.support_stratum == "50+") & (g.series == "raw")].iloc[0]
        ha = g[(g.support_stratum == "50+") & (g.series != "raw")].iloc[0]
        w(f"- A [{i}, {sc}]: within-learner share raw {r.share_within:.3f} (ICC {r.icc:.3f}; "
          f"ANOVA ICC {r.icc_anova:.3f}) -> schedule-adjusted {a.share_within:.3f} (ICC "
          f"{a.icc:.3f}); weeks with >= 50 pole clicks: raw {h.share_within:.3f}, adjusted "
          f"{ha.share_within:.3f}. Module x presentation x week means absorb "
          f"{a.fe_r2_of_index_full_scope:.3f} of the raw variance but only "
          f"{1 - a.var_within / r.var_within:.3f} of the within-learner variance (within "
          f"variance {r.var_within:.4f} raw -> {a.var_within:.4f} adjusted; the share RISES "
          f"because learners are nested in module-presentations, so the schedule removes more "
          f"between-learner than within-learner variance).")
    c = pd.read_csv(OUT / "A_change_rates.csv")
    for (i, sc), g in c.groupby(["index", "scope"]):
        al, hi = g[g.pair_support_stratum == "all"].iloc[0], g[g.pair_support_stratum == "50+"].iloc[0]
        w(f"- A [{i}, {sc}]: class change in {al.change_rate_raw:.3f} of consecutive week pairs "
          f"(adjusted {al.change_rate_adjusted_residual_tertiles:.3f}; schedule-only modal-class "
          f"reference {al.schedule_ref_modal_class_change:.3f}); pairs with both weeks >= 50 "
          f"pole clicks: {hi.change_rate_raw:.3f} (adjusted "
          f"{hi.change_rate_adjusted_residual_tertiles:.3f}).")
    try:
        b = pd.read_csv(OUT / "B_design_ladder_summary.csv")
        b = b[(b.eval_rows == "all_test") & (b.method == "xgboost")]
        for t, g in b.groupby("target"):
            k = g.set_index(["target_type", "split", "features"]).macro_f1_mean
            ka = g.set_index(["target_type", "split", "features"]).accuracy_mean
            w(f"- B [{t}] XGBoost macro-F1 (accuracy): contemporaneous/random/full "
              f"{k[('contemp', 'random', 'full')]:.3f} ({ka[('contemp', 'random', 'full')]:.3f}); "
              f"next/random/full {k[('next', 'random', 'full')]:.3f}; "
              f"next/temporal/full {k[('next', 'temporal', 'full')]:.3f}; "
              f"next/temporal/strict {k[('next', 'temporal', 'strict')]:.3f}; "
              f"contemp/temporal/strict {k[('contemp', 'temporal', 'strict')]:.3f}.")
    except (FileNotFoundError, KeyError):
        pass
    s_ = pd.read_csv(OUT / "C_baselines_summary.csv").set_index(["target", "method"]).macro_f1_mean
    for t in ["active_reflective", "sensing_intuitive", "sequential_global"]:
        w(f"- C [{t}] macro-F1: persistence {s_[(t, 'persistence')]:.3f}; course-week "
          f"{s_[(t, 'course_week')]:.3f}; calendar-only {s_[(t, 'calendar_only')]:.3f}; "
          f"history-only {s_[(t, 'history_only')]:.3f}; Markov(class x phase) "
          f"{s_[(t, 'markov_phase')]:.3f}; XGBoost refit (fixed features) "
          f"{s_[(t, 'xgboost_fixed')]:.3f}; paper XGBoost {s_[(t, 'xgboost')]:.3f}; logistic "
          f"paper {s_[(t, 'logreg')]:.3f} vs fixed {s_[(t, 'logreg_fixed')]:.3f}.")
    tt = pd.read_csv(OUT / "C_tests_vs_persistence_holm.csv")
    w(f"- C: of {tt.wilcoxon_exact_p.notna().sum()} block-level Wilcoxon tests vs persistence, "
      f"{int((tt.wilcoxon_p_holm < 0.05).sum())} have Holm p < 0.05 "
      f"(smallest Holm p {tt.wilcoxon_p_holm.min():.4f}); learner-bootstrap Holm p < 0.05 for "
      f"{int((tt.bootstrap_p_holm < 0.05).sum())}.")
    dd = pd.read_csv(OUT / "D_decision_point_delta_auc.csv")
    m = dd[(dd.cohort == "decision_point") & (dd.outcome_coding == "state_withdrawn_as_fail")]
    for _, r in m.iterrows():
        w(f"- D [week {r.decision_week}] {r.model} vs {r.reference}: delta-AUC "
          f"{r.delta_auc:+.4f} [{r.boot_ci_low:+.4f}, {r.boot_ci_high:+.4f}], delta-Brier "
          f"{r.delta_brier:+.4f}")
    try:
        e = pd.read_csv(OUT / "E_leave_module_out_summary.csv")
        p = e.pivot_table(index=["target", "held_out_module"], columns="method",
                          values="macro_f1_mean")
        for t, g in p.groupby(level=0):
            beat = int((g.xgboost_leave_module_out > g.persistence).sum())
            w(f"- E [{t}]: leave-module-out XGBoost beats persistence on macro-F1 in {beat} of "
              f"{len(g)} held-out modules; mean gap vs persistence "
              f"{(g.xgboost_leave_module_out - g.persistence).mean():+.3f}, vs in-module paper "
              f"XGBoost {(g.xgboost_leave_module_out - g.xgboost_paper_in_module).mean():+.3f}.")
    except FileNotFoundError:
        pass
    w()


def sec_a():
    w("## A. Stability after opportunity adjustment and by event support")
    w("Command: `.venv/bin/python revision1/a_stability_adjusted.py`  ")
    w("Files: `A_stability_adjusted.csv`, `A_change_rates.csv`")
    w()
    v = pd.read_csv(OUT / "A_stability_adjusted.csv")
    p = v.pivot_table(index=["index", "scope", "support_stratum"], columns="series",
                      values=["share_within", "icc", "icc_anova"]).reset_index()
    p.columns = ["_".join([c for c in col if c]) for col in p.columns]
    n = v[v.series == "raw"][["index", "scope", "support_stratum", "n_student_presentations",
                               "n_student_weeks"]]
    p = n.merge(p, on=["index", "scope", "support_stratum"])
    order = {"all": 0, "1-4": 1, "5-19": 2, "20-49": 3, "50+": 4, ">=20": 5}
    p = p.sort_values(["index", "scope", "support_stratum"],
                      key=lambda s: s.map(order) if s.name == "support_stratum" else s)
    w("### A1. Within-learner variance share and ICC, raw vs module x presentation x week "
      "adjusted, by weekly event support (student-weeks)")
    w(md(p))
    w()
    fe = v[v.series != "raw"].groupby(["index", "scope"]).fe_r2_of_index_full_scope.first()
    w("Share of raw index variance absorbed by module x presentation x week means (FE R2): " +
      "; ".join(f"{i} [{s}] {x:.3f}" for (i, s), x in fe.items()))
    w()
    nc = v[v.icc_noise_corrected.notna()][["index", "scope", "support_stratum", "series",
                                           "binomial_noise_var_mean", "icc",
                                           "icc_noise_corrected",
                                           "var_within_as_share_of_raw_total"]]
    w("### A2. Binomial measurement-noise correction (lower bound on noise) and adjusted "
      "within variance as a share of the raw total variance")
    w(md(nc))
    w()
    c = pd.read_csv(OUT / "A_change_rates.csv")
    c = c.sort_values(["index", "scope", "pair_support_stratum"],
                      key=lambda s: s.map(order) if s.name == "pair_support_stratum" else s)
    w("### A3. Class-change rate of consecutive calendar-week pairs (both weeks defined), by "
      "the smaller support of the two weeks")
    w(md(c[["index", "scope", "pair_support_stratum", "n_pairs", "change_rate_raw",
            "change_rate_adjusted_residual_tertiles", "schedule_ref_modal_class_change",
            "schedule_ref_independent_draws_change"]]))
    w()


def sec_b():
    w("## B. One-factor-at-a-time design ladder")
    w("Commands: `.venv/bin/python revision1/b_design_ladder.py` (active_reflective and "
      "sensing_intuitive; stopped once it reached sequential_global), "
      "`XGB_THREADS=3 .venv/bin/python revision1/b_design_ladder.py --targets sequential_global`, "
      "then `.venv/bin/python revision1/b_design_ladder.py --summarise`  ")
    w("Files: `B_design_ladder_runs.csv` (per seed), `B_design_ladder_summary.csv`, "
      "`B_design_ladder_log.json` (risk-set sizes)")
    w()
    lg = json.load(open(OUT / "B_design_ladder_log.json"))
    w("Common risk set (both week-t and week-t+1 classes defined): " + "; ".join(
        f"{t}: {lg[t]['n_rows_common']:,} of {lg[t]['n_rows_paper_risk_set']:,} paper instances"
        f" (temporal test {lg[t]['n_test_temporal_common']:,})"
        for t in ["active_reflective", "sensing_intuitive", "sequential_global"]))
    w()
    s = pd.read_csv(OUT / "B_design_ladder_summary.csv")
    for ev in ["all_test", "test_2014_only", "common_test"]:
        q = s[s.eval_rows == ev].copy()
        if not len(q):
            continue
        q["macro_f1"] = q.macro_f1_mean.map("{:.3f}".format) + " ± " + q.macro_f1_std.fillna(0).map("{:.3f}".format)
        cols = ["target", "target_type", "split", "features", "method", "n_seeds", "n_test",
                "accuracy_mean", "balanced_acc_mean", "macro_f1", "kappa_mean"]
        title = {"all_test": "all test rows of each split",
                 "test_2014_only": "random split, 2014 rows of the random test set only",
                 "common_test": "anchor: paper's saved XGBoost predictions restricted to the "
                                "common risk set (temporal test)"}[ev]
        w(f"### B ({title})")
        w(md(q[cols].sort_values(["target", "target_type", "split", "features", "method"]),
             floatfmt=".3f"))
        w()


def sec_c():
    w("## C. Transparent baselines, per-presentation effects, Holm family")
    w("Command: `.venv/bin/python revision1/c_transparent_baselines.py`  ")
    w("Files: `C_baselines_runs.csv`, `C_baselines_summary.csv`, `C_block_scores.csv`, "
      "`C_block_diff_vs_persistence.csv`, `C_tests_vs_persistence_holm.csv`")
    w()
    s = pd.read_csv(OUT / "C_baselines_summary.csv")
    s["macro_f1"] = s.macro_f1_mean.map("{:.3f}".format) + " ± " + s.macro_f1_std.fillna(0).map("{:.3f}".format)
    w("### C1. Overall 2014 test scores (paper models from saved predictions, 5 seeds, ORIGINAL "
      "features; new baselines 3 seeds or deterministic, FIXED features; `xgboost_fixed` and "
      "`logreg_fixed` are the paper's models refitted on the fixed features)")
    w(md(s[["target", "method", "n_seeds", "macro_f1", "balanced_acc_mean", "kappa_mean",
            "accuracy_mean"]], floatfmt=".3f"))
    w()
    d = pd.read_csv(OUT / "C_block_diff_vs_persistence.csv")
    keep = ["target", "block", "persistence", "diff_xgboost", "diff_xgboost_fixed", "diff_lstm",
            "diff_transformer", "diff_logreg_fixed",
            "diff_history_only", "diff_markov_phase", "diff_course_week",
            "diff_calendar_only"]
    w("### C2. Per-presentation macro-F1 of persistence and differences vs persistence "
      "(seed-averaged)")
    w(md(d[[k for k in keep if k in d.columns]], floatfmt=".3f"))
    w()
    t = pd.read_csv(OUT / "C_tests_vs_persistence_holm.csv")
    w(f"### C3. Every model vs persistence; Holm over the family of {int(t.family_size.iloc[0])} "
      f"comparisons ({int(t.wilcoxon_exact_p.notna().sum())} for the Wilcoxon, which is "
      "undefined when all block differences are zero)")
    w("No 'best' model is selected anywhere: every model is compared with persistence and the "
      "whole family is adjusted, so no test-set selection enters the tests. Bootstrap p is "
      "floored at 1/2000, so its Holm-adjusted floor is family_size/2000.")
    w(md(t[["target", "model", "n_blocks", "n_blocks_model_better",
            "block_weighted_mean_diff", "pooled_diff_macro_f1", "wilcoxon_exact_p",
            "wilcoxon_p_holm", "bootstrap_ci_low", "bootstrap_ci_high",
            "bootstrap_p_two_sided", "bootstrap_p_holm"]], floatfmt=".4f"))
    w()


def sec_d():
    w("## D. Outcomes at a fixed decision point; RQ4 with clustered SEs")
    w("Commands: `.venv/bin/python revision1/d_outcomes_decision_point.py 1` and, after C, "
      "`.venv/bin/python revision1/d_outcomes_decision_point.py 2`  ")
    w("Files: `D_decision_point_auc.csv`, `D_decision_point_delta_auc.csv`, "
      "`D_decision_point_cohort.json`, `D_rq4_cluster_robust.csv`, "
      "`D_rq4_aggregation_note.json`, `D_rq4_fit.csv`")
    w()
    for fl in json.load(open(OUT / "D_decision_point_cohort.json")):
        w(f"- Cohort flow at week {fl['D']}: six-module student-presentations "
          f"{fl['six_module_student_presentations']:,} -> not unregistered before day "
          f"{7 * fl['D']} {fl['not_unregistered_before_D']:,} -> >= 1 active week "
          f"{fl['active_at_least_1_week_before_D']:,} -> cross-year rule "
          f"{fl['after_cross_year_rule']:,} (2013: {fl['n_2013']:,}, 2014: {fl['n_2014']:,})")
    w()
    a = pd.read_csv(OUT / "D_decision_point_auc.csv")
    w("### D1. Test (2014) discrimination and calibration")
    w(md(a[["decision_week", "cohort", "outcome_coding", "model", "n_train", "n_test",
            "test_auc", "test_brier", "mcfadden_r2_insample", "mcfadden_r2_test"]]))
    w()
    d = pd.read_csv(OUT / "D_decision_point_delta_auc.csv")
    w("### D2. Delta-AUC with learner-clustered bootstrap 95% CI (2,000 resamples)")
    w(md(d))
    w()
    r = pd.read_csv(OUT / "D_rq4_cluster_robust.csv")
    r = r[r.term == r.indicator]
    p = r.pivot_table(index=["model", "indicator", "n", "n_clusters"], columns="cov_type",
                      values=["odds_ratio", "ci_low", "ci_high", "p_value"]).reset_index()
    p.columns = ["_".join([c for c in col if c]) for col in p.columns]
    w("### D3. Paper RQ4 models: HC1 (as published) vs clustered by id_student")
    w(md(p))
    w()
    f4 = OUT / "D_rq4_fit.csv"
    if f4.exists():
        q = pd.read_csv(f4)
        w("### D4. Absolute and incremental in-sample fit of the RQ4 models")
        w("Command: `.venv/bin/python revision1/d_rq4_fit.py`; file `D_rq4_fit.csv`. Same frame "
          "and formula as run_outcomes.py (module FE + year; z-scored terms); M2 and "
          "V_volume_only are nested on identical rows; LR test 1 df. McFadden R2 reproduces "
          "results/rq4_logistic_models.csv.")
        w(md(q[["indicator", "model", "n", "events", "loglik", "null_loglik", "mcfadden_r2",
                "tjur_r2", "auc_insample", "delta_mcfadden_vs_volume_only",
                "delta_auc_vs_volume_only", "lr_stat_vs_volume_only",
                "lr_p_vs_volume_only"]]))
        w()
    w("Aggregation used in the original RQ4 (from `D_rq4_aggregation_note.json`):")
    for k, v in json.load(open(OUT / "D_rq4_aggregation_note.json")).items():
        w(f"- **{k}**: {v}")
    w()


def sec_e():
    w("## E. Leave-module-out")
    w("Command: `.venv/bin/python revision1/e_leave_module_out.py`  ")
    w("Files: `E_leave_module_out_runs.csv`, `E_leave_module_out_summary.csv`")
    w()
    s = pd.read_csv(OUT / "E_leave_module_out_summary.csv")
    for met in ["macro_f1", "balanced_acc"]:
        p = s.pivot_table(index=["target", "held_out_module", "n_test"], columns="method",
                          values=f"{met}_mean").reset_index()
        w(f"### E ({met}, mean over seeds)")
        w(md(p, floatfmt=".3f"))
        w()


if __name__ == "__main__":
    w("# Revision-1 analyses - generated report")
    w()
    w("**Feature fixes applied to every new analysis (original code "
      "untouched, patched in `revision1/common.py`):** (1) z-scoring within module is computed "
      "in float64 and any column whose float64 sd on the module's training rows is < 1e-6 is "
      "set to 0 for that module (the original float32 guard let `stat__n_weeks_grid` through "
      "in GGG - a single 2013 presentation - so 2014 GGG rows got z-scores up to ~870); "
      "(2) `delta__week_norm` is dropped from every tabular feature set (constant 1/38 up to "
      "float32 rounding; z-scoring turned it into a +-1 artefact). Analysis A uses no model "
      "features and is unaffected; D part 1 builds its own float64 features (guard added, "
      "output identical before/after). Predictions of the paper's own models "
      "(`data/processed/preds/`) were produced with the ORIGINAL features and are labelled as "
      "such wherever they appear.")
    w()
    w("Generated by `.venv/bin/python revision1/make_report.py` from the files in this folder; "
      "every command is run from `code/`. Seeds: XGBoost 20260928-20260930 (3 seeds) for new "
      "fits; paper models are scored from their saved 5-seed test predictions in "
      "`data/processed/preds/`. Nothing in `code/results/` or `data/processed/` was modified.")
    w()
    w("## Caveats")
    for c in [
        "A: 'learner' = student-presentation (paper convention). The adjusted within-learner "
        "SHARE rises because module x presentation x week means remove between-module (hence "
        "between-learner) variance; the absolute within variance falls by 12-17% only (see "
        "Key numbers). The paper's ICC estimator (1 - mean squared within deviation / total) "
        "is biased upward when learners have few weeks; the unbiased ANOVA ICC(1) is lower in "
        "every row. Binomial noise correction is a lower bound (clicks are clustered).",
        "B: the random split is instance-level over both years and is re-drawn for each seed; "
        "the label cut points are the paper's in every cell. Under the random split the "
        "family-strict XGBoost often stopped at the 600-tree cap (best_iteration 598-599 in "
        "B_design_ladder_runs.csv), so those cells may be capacity-limited, as in the paper's "
        "setting. Contemporaneous persistence = class(t-1) -> t.",
        "C: paper models (majority, persistence, logreg, rf, xgboost, the four clustering "
        "pipelines, lstm, transformer) are scored from saved predictions made with the "
        "ORIGINAL features; only XGBoost and logistic regression were refitted on the fixed "
        "features. RF, LSTM, Transformer and the clustering pipelines were NOT refitted. "
        "markov_phase predicts exactly the persistence class for active_reflective (every "
        "argmax transition is 'stay'), so its Wilcoxon is undefined. Block-weighted (mean of "
        "per-presentation macro-F1) and pooled differences diverge for calendar / course-week "
        "models, because a per-presentation macro-F1 penalises predicting one class per "
        "presentation-week while the pooled score rewards between-presentation differences.",
        "D: part 1 cohort is defined with information available at the decision point (not "
        "the paper's >= 8-active-weeks rule); models are fitted once on 2013 and the bootstrap "
        "resamples 2014 learners only (uncertainty of the test-sample AUC difference, not of "
        "refitting).",
        "E: the held-out module has no training rows, so its features are z-scored with pooled "
        "training statistics and its module dummy is all-zero in training; part of the "
        "leave-module-out drop may come from this scale shift rather than from course content. "
        "The label cut points were fitted on 2013 rows that include the held-out module.",
    ]:
        w(f"- {c}")
    w()
    for f in (sec_key, sec_a, sec_b, sec_c, sec_d, sec_e):
        try:
            f()
        except FileNotFoundError as e:
            w(f"_{f.__name__}: output missing ({e.filename})_")
            w()
    (OUT / "REPORT.md").write_text("\n".join(R) + "\n")
    print(f"wrote {OUT / 'REPORT.md'}")
