"""Merge the robustness-supplement numbers into results/paper_numbers.json.

This script ONLY ADDS top-level keys. It never touches a key written by
make_paper_numbers.py, so no headline number can change. Run it AFTER
make_paper_numbers.py:

    python make_paper_numbers.py && python add_supplementary_numbers.py

Keys added
  mapping_robustness      four independent label definitions (supplement S1)
  permutation_nulls       within-learner and global label shuffles (S1)
  cohort_sensitivity      prefix-based vs retrospective cohort filter (S4)
  epm_replication         second platform: UCI Educational Process Mining (S2)
  lsaudit                 the released audit kit and its worked OULAD example (S3)
"""
import glob
import json

import numpy as np
import pandas as pd

from config import RESULTS_DIR

PROTECTED_NOTE = ("added by add_supplementary_numbers.py; make_paper_numbers.py owns "
                  "every other key and none of them is modified here")


def jload(n):
    p = RESULTS_DIR / n
    return json.load(open(p)) if p.exists() else None


def cload(n):
    p = RESULTS_DIR / n
    return pd.read_csv(p) if p.exists() else None


def main():
    path = RESULTS_DIR / "paper_numbers.json"
    P = json.load(open(path))
    before = set(P)
    new = {}

    # ------------------------------------------------------------ S1 mapping robustness
    t = cload("table_mapping_robustness.csv")
    v = jload("mapping_robustness_verdict.json")
    defs = jload("mapping_variants_definitions.json")
    rel = cload("mapping_variants_reliability.csv")
    if t is not None:
        new["mapping_robustness"] = {
            "_source": ["mapping_variants.py", "run_mapping_robustness.sh",
                        "table_mapping_robustness.py"],
            "_note": ("Four independent activity-type -> label definitions on one cohort, "
                      "split, feature set, cut-point rule and seed set (3 seeds; the "
                      "headline table uses 5). Variant B reproduces the published "
                      "reliability numbers exactly, which is the check that the pipeline "
                      "is the same one."),
            "definitions": defs,
            "reliability_rows": rel.to_dict("records") if rel is not None else None,
            "table_rows": t.to_dict("records"),
            "verdict": v}

    n = cload("table_permutation_null.csv")
    if n is not None:
        new["permutation_nulls"] = {
            "_source": ["run_robustness_extras.sh", "table_mapping_robustness.py"],
            "_note": ("within_learner shuffles a learner's own week-(t+1) labels among "
                      "their own instances (destroys temporal order, keeps the learner's "
                      "marginal); global shuffles labels across learners inside each side "
                      "of the split."),
            "rows": n.to_dict("records")}

    # --------------------------------------------------------- S4 cohort sensitivity
    runs = [f for f in glob.glob(str(RESULTS_DIR / "mapping_robustness_runs*.csv"))
            if "_check" not in f]
    if runs:
        r = pd.concat([pd.read_csv(f) for f in runs], ignore_index=True)
        r = r[r.permute == "none"]
        if r.cohort.nunique() > 1:
            a = (r.groupby(["index", "mode", "cohort", "method"])
                 .macro_f1.agg(["mean", "std", "count"]).reset_index())
            logs = {c: jload(f"dataset_log{'' if c == 'retrospective' else '_' + c}.json")
                    for c in ["retrospective", "prefix"]}
            new["cohort_sensitivity"] = {
                "_source": ["dataset.py --cohort prefix", "run_robustness_extras.sh"],
                "_note": ("retrospective = >= 8 active weeks over the whole presentation "
                          "(the protocol behind every headline number; it uses "
                          "information unavailable at prediction time). prefix = >= 4 "
                          "active weeks among weeks 0-7, which a deployment could apply."),
                "dataset_logs": logs,
                "rows": a.to_dict("records")}

    # ------------------------------------------------------------- S2 EPM replication
    e = cload("table_epm_replication.csv")
    ev = jload("epm_replication_verdict.json")
    if e is not None:
        new["epm_replication"] = {
            "_source": ["epm_build.py", "epm_indices.py", "epm_forecast.py",
                        "epm_report.py"],
            "_dataset": ("UCI Educational Process Mining (EPM), Vahdat, Oneto, Anguita, "
                         "Funk & Rauterberg 2015, EC-TEL 2015, "
                         "doi 10.1007/978-3-319-24258-3_26. 115 first-year engineering "
                         "students, University of Genoa, 6 Deeds laboratory sessions."),
            "build_log": jload("epm_build_log.json"),
            "indices_summary": jload("epm_indices_summary.json"),
            "mapping": (cload("epm_mapping.csv").to_dict("records")
                        if cload("epm_mapping.csv") is not None else None),
            "count_vs_time": (cload("epm_count_vs_time.csv").to_dict("records")
                              if cload("epm_count_vs_time.csv") is not None else None),
            "table_rows": e.to_dict("records"),
            "permutation_importance": (
                cload("epm_forecast_permutation_importance.csv").to_dict("records")
                if cload("epm_forecast_permutation_importance.csv") is not None else None),
            "verdict": ev}

    # ------------------------------------------------------------------- S3 lsaudit
    ex = jload("lsaudit_example_oulad.json")
    if ex is not None:
        new["lsaudit"] = {
            "_source": ["lsaudit/", "python -m lsaudit.example_oulad"],
            "_note": ("Released audit kit: leakage probe + strict-family ablation, "
                      "majority/persistence baselines, temporal split builder with "
                      "learner grouping, degeneracy detector. 24 unit tests "
                      "(`python -m unittest discover -s lsaudit/tests -t .`)."),
            "worked_example_oulad": ex}

    P.update(new)
    P["_supplementary_provenance"] = {
        "note": PROTECTED_NOTE,
        "keys_added": sorted(new),
        "keys_already_present_and_untouched": sorted(before)}
    with open(path, "w") as f:
        json.dump(P, f, indent=2, default=str)
    print("added:", sorted(new))
    print("untouched:", len(before), "existing top-level keys")


if __name__ == "__main__":
    main()
