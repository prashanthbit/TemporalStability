"""Cohort flow from 32,593 student-presentations to the modelled instances, handling
of learners present in both years, withdrawals, undefined weeks, persistence coverage,
the prefix-cohort protocol, banked submissions and missing exam dates.

Reads : data/processed/{student_presentation, weekly_activity, model_instances,
        model_student_presentations, model_instances_prefix,
        model_student_presentations_prefix, assessment_calendar}.parquet
        results/{dataset_log, dataset_log_prefix, build_weekly_log}.json,
        results/model_runs*.csv, results/mapping_robustness_runs*.csv
Writes: results/revision1/details/r14_cohort_flow.csv
        results/revision1/details/r14_coverage_by_method.csv
        results/revision1/details/r14_prefix_vs_main.csv
        results/revision1/details/r14_summary.json

Run:  cd code && .venv/bin/python revision1/extract_r14_cohort.py
"""
import glob
import json

import numpy as np
import pandas as pd

from extract_common import KEY, PROC_DIR, RESULTS_DIR, dump_json, out

MODULES = ["AAA", "BBB", "DDD", "EEE", "FFF", "GGG"]
TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]


def main():
    sp = pd.read_parquet(PROC_DIR / "student_presentation.parquet")
    dl = json.load(open(RESULTS_DIR / "dataset_log.json"))
    dlp = json.load(open(RESULTS_DIR / "dataset_log_prefix.json"))
    bw = json.load(open(RESULTS_DIR / "build_weekly_log.json"))
    msp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")

    flow = []

    def step(name, n_sp, n_students, rule, src):
        flow.append(dict(step=name, student_presentations=n_sp, distinct_students=n_students,
                         rule=rule, source=src))

    step("0 all OULAD", len(sp), sp.id_student.nunique(),
         "every row of studentInfo.csv", "student_presentation.parquet")
    yrs_all = sp.groupby("id_student").presentation_year.nunique()
    multi_all = sp.groupby("id_student").size()
    s1 = sp[sp.code_module.isin(MODULES)]
    step("1 six shared modules", len(s1), s1.id_student.nunique(),
         "drop module CCC (2014 only: 4,434 sp)", "dataset.py MODULES")
    s2 = s1[s1.n_active_weeks >= 8]
    step("2 >=8 active weeks", len(s2), s2.id_student.nunique(),
         "n_active_weeks >= 8 over the WHOLE presentation (retrospective)",
         "dataset.py MIN_ACTIVE_WEEKS")
    assert len(s2) == dl["student_presentations_after_cohort_filter"]
    y2 = s2.groupby("id_student").presentation_year.nunique()
    both2 = set(y2[y2 > 1].index)
    drop = s2.id_student.isin(both2) & (s2.presentation_year == 2014)
    s3 = s2[~drop]
    step("3 cross-year de-duplication", len(s3), s3.id_student.nunique(),
         f"{len(both2)} learners in both 2013 and 2014 keep their 2013 rows only; "
         f"{int(drop.sum())} 2014 sp dropped", "dataset.py")
    assert len(s3) == len(msp)
    s3y = s3.groupby("presentation_year").size().to_dict()
    n_inst = len(r)
    flow.append(dict(step="4 instances (sp, t)", student_presentations=r.sp_index.nunique(),
                     distinct_students=r.id_student.nunique(),
                     rule="every grid week t with 3 <= t <= last grid week - 1 (t+1 must "
                          "exist in the presentation grid); MIN_T=3",
                     source=f"model_instances.parquet: {n_inst} rows",
                     instances=n_inst))
    for tgt in TARGETS:
        lab = r[f"cls_{tgt}"].notna()
        for s in ["train", "val", "test"]:
            m = lab & (r.split == s)
            flow.append(dict(step=f"5 labelled {tgt} [{s}]",
                             student_presentations=r.loc[m, "sp_index"].nunique(),
                             distinct_students=r.loc[m, "id_student"].nunique(),
                             rule="index at week t+1 defined (>=1 click in either pole)"
                                  + ("; DDD/FFF/GGG only" if tgt == "sensing_intuitive"
                                     else ""),
                             source="model_instances.parquet", instances=int(m.sum())))
    flow = pd.DataFrame(flow)
    flow.to_csv(out("r14_cohort_flow.csv"), index=False)

    # ------------------------------------------- withdrawals and undefined weeks
    te = r.split == "test"
    sp_unreg = msp.set_index("sp_index")
    r = r.join(sp_unreg[["date_unregistration", "final_result", "n_weeks_grid"]],
               on="sp_index", rsuffix="_sp")
    unreg_week = np.floor(r.date_unregistration / 7)
    after = r.date_unregistration.notna() & ((r.t + 1) > unreg_week)
    wd = dict(
        sp_withdrawn_in_model_cohort=int((msp.final_result == "Withdrawn").sum()),
        sp_with_unregistration_date=int(msp.date_unregistration.notna().sum()),
        share_sp_withdrawn=float((msp.final_result == "Withdrawn").mean()),
        instances_with_t_plus_1_after_unregistration=int(after.sum()),
        test_instances_t_plus_1_after_unregistration=int((after & te).sum()),
        labelled_ar_test_instances_after_unregistration=int(
            (after & te & r.cls_active_reflective.notna()).sum()),
        note="Weeks after unregistration stay in the dense grid as zero-click weeks; the "
             "index is undefined there, so they produce no label and drop out of every "
             "metric. A week after unregistration is only labelled if the learner still "
             "clicked in it.")
    cov = []
    runs = pd.concat([pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("model_runs*.csv"))])
    runs = runs[~runs.method.str.endswith("_smoke")].drop_duplicates(
        ["target", "mode", "method", "seed"], keep="last")
    for tgt in TARGETS:
        lab = r[f"cls_{tgt}"].notna()
        scope = r.code_module.isin(["DDD", "FFF", "GGG"]) if tgt == "sensing_intuitive" \
            else pd.Series(True, index=r.index)
        n_scope_test = int((te & scope).sum())
        n_lab = int((te & lab).sum())
        undefined_t = int((te & lab & r[f"persist_{tgt}"].isna()).sum())
        pn = runs[(runs.target == tgt) & (runs["mode"] == "full") &
                  (runs.method == "persistence")].notes.iloc[0]
        cov.append(dict(index=tgt, protocol="main (retrospective)",
                        test_rows_in_scope=n_scope_test, test_labelled=n_lab,
                        share_test_rows_labelled=n_lab / n_scope_test,
                        persistence_week_t_undefined=undefined_t,
                        persistence_share_fallback_to_train_majority=undefined_t / n_lab,
                        persistence_note_in_model_runs=pn,
                        coverage_all_learned_methods=1.0,
                        denominator_all_methods=n_lab))
    # prefix build
    rp = pd.read_parquet(PROC_DIR / "model_instances_prefix.parquet")
    tep = rp.split == "test"
    for tgt in TARGETS:
        lab = rp[f"cls_{tgt}"].notna()
        scope = rp.code_module.isin(["DDD", "FFF", "GGG"]) if tgt == "sensing_intuitive" \
            else pd.Series(True, index=rp.index)
        n_lab = int((tep & lab).sum())
        und = int((tep & lab & rp[f"persist_{tgt}"].isna()).sum())
        cov.append(dict(index=tgt, protocol="prefix (>=4 active of weeks 0-7)",
                        test_rows_in_scope=int((tep & scope).sum()), test_labelled=n_lab,
                        share_test_rows_labelled=n_lab / int((tep & scope).sum()),
                        persistence_week_t_undefined=und,
                        persistence_share_fallback_to_train_majority=und / n_lab,
                        coverage_all_learned_methods=1.0, denominator_all_methods=n_lab))
    cov = pd.DataFrame(cov)
    cov.to_csv(out("r14_coverage_by_method.csv"), index=False)

    # ------------------------------------------- prefix vs main model scores
    files = [f for f in glob.glob(str(RESULTS_DIR / "mapping_robustness_runs*.csv"))
             if "_check" not in f]
    mr = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(
        ["variant", "index", "mode", "cohort", "permute", "method", "seed"], keep="last")
    mr = mr[(mr.variant == "B_ours") & (mr.permute == "none") & (mr["mode"] == "full")]
    a = mr.groupby(["index", "cohort", "method"]).agg(
        macro_f1=("macro_f1", "mean"), n_seeds=("seed", "nunique"),
        n_test=("n_test", "first")).reset_index()
    pv = a.pivot_table(index=["index", "method"], columns="cohort",
                       values=["macro_f1", "n_test", "n_seeds"]).reset_index()
    pv.columns = ["_".join(c).strip("_") for c in pv.columns]
    pv = pv.dropna(subset=["macro_f1__prefix"])
    pv["diff_prefix_minus_main"] = pv["macro_f1__prefix"] - pv["macro_f1_retrospective"]
    pv.to_csv(out("r14_prefix_vs_main.csv"), index=False)

    # ------------------------------------------- assessment handling
    ac = pd.read_parquet(PROC_DIR / "assessment_calendar.parquet")
    imp = ac[ac.due_date_imputed]
    asm = dict(
        banked_submissions_total=bw["submissions_banked"],
        banked_handling="excluded from every timing/score/count feature (n_submitted, "
                        "days_early_*, n_sub_*, n_late_*); counted separately as n_banked, "
                        "which is NOT in the model feature list (dataset.WEEK_FEATURES)",
        exams_without_date=int(len(imp)),
        exams_without_date_list=imp[["code_module", "code_presentation",
                                     "id_assessment"]].astype(str).to_dict("records"),
        exams_without_date_in_6_modules=int(imp.code_module.isin(MODULES).sum()),
        missing_exam_date_handling="due_date imputed as module_presentation_length (the "
                                   "OULAD convention that the exam sits at the end); "
                                   "enters the features only through the course-calendar "
                                   "count n_due_Exam (due_week = floor(date/7)); there is "
                                   "no days_early_Exam feature",
        submissions_before_day0=bw["submissions_before_day0"])

    S = dict(
        all_oulad_students_in_more_than_one_year=int((yrs_all > 1).sum()),
        all_oulad_students_with_more_than_one_sp=int((multi_all > 1).sum()),
        model_cohort_students_in_both_years=len(both2),
        model_cohort_2014_sp_dropped=int(drop.sum()),
        modelled_sp_by_year=s3y,
        modelled_students=int(s3.id_student.nunique()),
        modelled_students_with_2plus_sp_same_year=int(
            (s3.groupby(["id_student", "presentation_year"]).size() > 1).sum()),
        val_split_rule="20% of 2013 learners (id_student) drawn with "
                       "np.random.default_rng(20260928); all their 2013 instances",
        prefix_cohort=dict(after_filter=dlp["student_presentations_after_cohort_filter"],
                           students_in_both_years=dlp["students_in_both_years"],
                           dropped_2014=dlp["student_presentations_dropped_cross_year_2014"],
                           instances=dlp["instances"],
                           labelled={t: dlp[f"labelled_{t}"] for t in TARGETS}),
        prefix_vs_main_max_abs_diff=float(pv.diff_prefix_minus_main.abs().max()),
        withdrawals=wd, assessments=asm)
    dump_json(S, "r14_summary.json")
    pd.set_option("display.width", 250)
    print(flow.to_string(index=False))
    print(cov.to_string(index=False))
    print(pv.to_string(index=False))
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
