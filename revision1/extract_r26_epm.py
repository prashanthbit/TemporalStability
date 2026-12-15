"""EPM replication details collated from the existing EPM outputs: cohort sizes per
index, mapping, uncertainty (student-clustered bootstrap CIs) and the protocol
differences from OULAD.

Reads : results/table_epm_replication.csv, results/epm_reliability.csv,
        results/epm_forecast_bootstrap_ci.csv, results/epm_mapping.csv,
        results/epm_build_log.json, results/epm_replication_verdict.json
Writes: results/revision1/details/r26_epm_cohort_and_ci.csv
        results/revision1/details/r26_epm_mapping.csv   (copy of epm_mapping.csv)

Run:  cd code && .venv/bin/python revision1/extract_r26_epm.py
"""
import json

import pandas as pd

from extract_common import RESULTS_DIR, out


def main():
    t = pd.read_csv(RESULTS_DIR / "table_epm_replication.csv")
    rel = pd.read_csv(RESULTS_DIR / "epm_reliability.csv")
    ci = pd.read_csv(RESULTS_DIR / "epm_forecast_bootstrap_ci.csv")
    w = ci.pivot_table(index=["construction", "index"], columns="method",
                       values=["ci_low", "ci_high"])
    w.columns = [f"{m}_{s}" for s, m in w.columns]
    w = w.reset_index()
    d = (t[["construction", "index", "n_students", "n_instances", "icc",
            "lag1_within_learner_r", "session_change_rate", "share_learners_changing_once",
            "majority_f1", "persistence_f1", "logreg_f1", "gbm_f1",
            "persistence_over_best_ratio", "finding2_persistence_competitive"]]
         .merge(rel[["construction", "index", "n_students", "n_students_ge3_sessions",
                     "n_student_sessions", "n_consecutive_pairs"]]
                .rename(columns={"n_students": "rel_n_students"}),
                on=["construction", "index"])
         .merge(w, on=["construction", "index"]))
    d["gbm_minus_persistence"] = d.gbm_f1 - d.persistence_f1
    d["persistence_ci_overlaps_gbm_ci"] = (d.persistence_ci_high >= d.gbm_ci_low)
    d.to_csv(out("r26_epm_cohort_and_ci.csv"), index=False)
    pd.read_csv(RESULTS_DIR / "epm_mapping.csv").to_csv(out("r26_epm_mapping.csv"),
                                                        index=False)
    v = json.load(open(RESULTS_DIR / "epm_replication_verdict.json"))
    pd.set_option("display.width", 250)
    print(d.round(3).T.to_string())
    print(json.dumps(v["b_persistence_competitive"], indent=1))
    print(json.dumps(v.get("nulls", {}), indent=1)[:1500])


if __name__ == "__main__":
    main()
