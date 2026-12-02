"""Second-platform replication, step 4: the supplement's EPM tables and the explicit
replicate / does-not-replicate verdict for each OULAD finding.

Inputs : results/epm_reliability.csv, epm_count_vs_time.csv, epm_forecast.csv,
         epm_forecast_bootstrap_ci.csv, epm_forecast_permutation_importance.csv,
         epm_indices_summary.json, epm_build_log.json
Outputs: results/table_epm_replication.csv / .md
         results/epm_replication_verdict.json

Run:  python epm_report.py
"""
import json

import numpy as np
import pandas as pd

from config import RESULTS_DIR

ICC_CEILING = 0.50
CHANGE_FLOOR = 0.50
COMPETITIVE_RATIO = 0.90
POSITION_GROUPS = ["session_position"]


def main():
    rel = pd.read_csv(RESULTS_DIR / "epm_reliability.csv")
    fc = pd.read_csv(RESULTS_DIR / "epm_forecast.csv")
    ci = pd.read_csv(RESULTS_DIR / "epm_forecast_bootstrap_ci.csv")
    imp = pd.read_csv(RESULTS_DIR / "epm_forecast_permutation_importance.csv")
    cvt = pd.read_csv(RESULTS_DIR / "epm_count_vs_time.csv")

    real = (fc[fc.permute == "none"]
            .groupby(["construction", "index", "method"])
            .agg(macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
                 n_instances=("n_instances", "first"),
                 n_students=("n_students", "first")).reset_index())
    piv = real.pivot_table(index=["construction", "index"], columns="method",
                           values="macro_f1")
    sdp = real.pivot_table(index=["construction", "index"], columns="method",
                           values="sd")
    n = real.groupby(["construction", "index"]).agg(
        n_instances=("n_instances", "first"), n_students=("n_students", "first"))

    rows = []
    for (kind, dim), r in piv.iterrows():
        rl = rel[(rel.construction == kind) & (rel["index"] == dim)].iloc[0]
        best = float(max(r.get("gbm", np.nan), r.get("logreg", np.nan)))
        pers, maj = float(r["persistence"]), float(r["majority"])
        cib = ci[(ci.construction == kind) & (ci["index"] == dim)].set_index("method")
        posimp = imp[(imp.construction == kind) & (imp["index"] == dim)]
        pos_share = float(posimp[posimp.group.isin(POSITION_GROUPS)]
                          .share_of_positive_importance.sum())
        own_share = float(posimp[posimp.group == "own_lagged_index"]
                          .share_of_positive_importance.sum())
        nullw = fc[(fc.permute == "within_learner") & (fc.construction == kind)
                   & (fc["index"] == dim)].groupby("method").macro_f1.mean()
        nullg = fc[(fc.permute == "global") & (fc.construction == kind)
                   & (fc["index"] == dim)].groupby("method").macro_f1.mean()
        rows.append(dict(
            construction=kind, index=dim,
            n_students=int(n.loc[(kind, dim), "n_students"]),
            n_instances=int(n.loc[(kind, dim), "n_instances"]),
            icc=float(rl.icc),
            share_variance_within_learner=float(rl.share_variance_within_learner),
            lag1_pearson_r=float(rl.lag1_pearson_r),
            lag1_within_learner_r=float(rl.lag1_within_learner_r),
            session_change_rate=float(rl.share_pairs_class_changed),
            share_learners_changing_once=float(rl.share_students_with_any_change),
            majority_f1=maj, persistence_f1=pers,
            logreg_f1=float(r["logreg"]), gbm_f1=float(r["gbm"]),
            majority_sd=float(sdp.loc[(kind, dim), "majority"]),
            persistence_sd=float(sdp.loc[(kind, dim), "persistence"]),
            logreg_sd=float(sdp.loc[(kind, dim), "logreg"]),
            gbm_sd=float(sdp.loc[(kind, dim), "gbm"]),
            gbm_ci_low=float(cib.loc["gbm", "ci_low"]),
            gbm_ci_high=float(cib.loc["gbm", "ci_high"]),
            persistence_ci_low=float(cib.loc["persistence", "ci_low"]),
            persistence_ci_high=float(cib.loc["persistence", "ci_high"]),
            best_model_f1=best,
            persistence_over_best_ratio=pers / best if best else np.nan,
            ci_overlap_best_vs_persistence=bool(
                float(cib.loc["gbm", "ci_low"]) <=
                float(cib.loc["persistence", "ci_high"])),
            share_importance_session_position=pos_share,
            share_importance_own_lagged_index=own_share,
            null_within_learner_gbm=float(nullw.get("gbm", np.nan)),
            null_within_learner_persistence=float(nullw.get("persistence", np.nan)),
            null_global_gbm=float(nullg.get("gbm", np.nan)),
            null_global_persistence=float(nullg.get("persistence", np.nan)),
            finding1_instability=bool(float(rl.icc) < ICC_CEILING and
                                      float(rl.share_students_with_any_change)
                                      >= CHANGE_FLOOR),
            finding2_persistence_competitive=bool(
                pers / best >= COMPETITIVE_RATIO and pers > maj)))
    t = pd.DataFrame(rows).sort_values(["construction", "index"]).reset_index(drop=True)
    t.to_csv(RESULTS_DIR / "table_epm_replication.csv", index=False)

    show = t[["construction", "index", "n_students", "n_instances", "icc",
              "lag1_within_learner_r", "session_change_rate",
              "share_learners_changing_once", "majority_f1", "persistence_f1",
              "logreg_f1", "gbm_f1", "gbm_ci_low", "gbm_ci_high",
              "persistence_over_best_ratio", "finding1_instability",
              "finding2_persistence_competitive"]].round(3)
    with open(RESULTS_DIR / "table_epm_replication.md", "w") as f:
        f.write("# EPM replication (macro-F1, mean over 3 seeds of 5-fold "
                "student-grouped CV)\n\n")
        f.write("Vahdat et al. (2015) Educational Process Mining: 115 students and 520 "
                "student-sessions in total; the reliability columns use all of them, and "
                "the forecasting columns use the `n_students` / `n_instances` shown, "
                "i.e. the students with at least two observed sessions followed by a "
                "consecutive one. CIs are a student-clustered bootstrap (2,000 "
                "resamples) of the seed-0 out-of-fold predictions. No sequence model is "
                "fitted; see epm_forecast.py for why.\n\n")
        f.write(show.to_markdown(index=False))
        f.write("\n\n## Count-based vs time-based indices\n\n")
        f.write(cvt.round(3).to_markdown(index=False))
        f.write("\n")

    verdict = dict(
        criteria=dict(icc_ceiling=ICC_CEILING, change_floor=CHANGE_FLOOR,
                      competitive_ratio=COMPETITIVE_RATIO),
        n_index_constructions=int(len(t)),
        a_within_person_instability=dict(
            replicates_for=int(t.finding1_instability.sum()), of=int(len(t)),
            icc_range=[float(t.icc.min()), float(t.icc.max())],
            within_learner_lag1_r_range=[float(t.lag1_within_learner_r.min()),
                                         float(t.lag1_within_learner_r.max())],
            session_change_rate_range=[float(t.session_change_rate.min()),
                                       float(t.session_change_rate.max())]),
        b_persistence_competitive=dict(
            replicates_for=int(t.finding2_persistence_competitive.sum()), of=int(len(t)),
            persistence_over_best_range=[float(t.persistence_over_best_ratio.min()),
                                         float(t.persistence_over_best_ratio.max())],
            n_with_overlapping_bootstrap_cis=int(
                t.ci_overlap_best_vs_persistence.sum())),
        c_models_lean_on_position_and_task_structure=dict(
            share_importance_session_position_range=[
                float(t.share_importance_session_position.min()),
                float(t.share_importance_session_position.max())],
            share_importance_own_lagged_index_range=[
                float(t.share_importance_own_lagged_index.min()),
                float(t.share_importance_own_lagged_index.max())]),
        count_vs_time_agreement=cvt.to_dict("records"),
        nulls=dict(
            within_learner_gbm_range=[float(t.null_within_learner_gbm.min()),
                                      float(t.null_within_learner_gbm.max())],
            within_learner_persistence_range=[
                float(t.null_within_learner_persistence.min()),
                float(t.null_within_learner_persistence.max())],
            global_persistence_range=[float(t.null_global_persistence.min()),
                                      float(t.null_global_persistence.max())],
            real_persistence_range=[float(t.persistence_f1.min()),
                                    float(t.persistence_f1.max())],
            global_gbm_range=[float(t.null_global_gbm.min()),
                              float(t.null_global_gbm.max())],
            note=("the within-learner null keeps each learner's marginal label "
                  "distribution, so a model that predicts 'what this learner usually "
                  "does' still scores above the majority rule; the global null "
                  "destroys learner identity as well.")))
    with open(RESULTS_DIR / "epm_replication_verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print(show.to_string(index=False))
    print()
    print(json.dumps(verdict, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
