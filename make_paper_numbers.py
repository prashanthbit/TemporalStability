"""Consolidate every number the manuscript may cite into results/paper_numbers.json, and
write the headline table (results/table_headline.csv / .md).

The manuscript must quote ONLY from paper_numbers.json. Every section carries `_source`
naming the file it came from, so each number traces back to the script that produced it.

Run:  python make_paper_numbers.py   (after aggregate.py, significance.py, paper_stats.py,
                                      run_shap.py, run_outcomes.py, scaling_check.py,
                                      index_relations.py, figures.py,
                                      sensing_module_evidence.py)
"""
import json

import numpy as np
import pandas as pd

from config import RESULTS_DIR

INDICES3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
HEADLINE_METHODS = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm",
                    "fcm_svm", "spectral_svm", "dpc_svm", "lstm", "transformer"]


def jload(n):
    return json.load(open(RESULTS_DIR / n))


def cload(n):
    p = RESULTS_DIR / n
    return pd.read_csv(p) if p.exists() else None


def fmt(m, s):
    return f"{m:.3f} ± {0.0 if pd.isna(s) else s:.3f}"


def main():
    dl, bw, fs = jload("dataset_log.json"), jload("build_weekly_log.json"), \
        jload("feasibility_summary.json")
    tm = cload("table_main.csv")
    full = tm[tm["mode"] == "full"]

    P = {"_provenance": {
        "generated_by": "code/make_paper_numbers.py",
        "pipeline": ["build_weekly.py", "feasibility.py", "label_design.py", "dataset.py",
                     "run_parallel.sh", "run_all_temporal.sh", "run_strict.sh",
                     "run_sensing_canonical.sh", "finalise.sh (aggregate.py)",
                     "significance.py", "paper_stats.py", "index_relations.py",
                     "sensing_module_evidence.py", "run_shap.py", "run_outcomes.py",
                     "scaling_check.py", "figures.py", "make_paper_numbers.py"],
        "seeds": [20260928, 20260929, 20260930, 20260931, 20260932],
        "software": {"python": "3.9.6", "pandas": "2.2.3", "numpy": "2.0.2",
                     "pyarrow": "17.0.0", "scikit-learn": "1.5.2", "xgboost": "2.1.3",
                     "torch": "2.4.1", "shap": "0.46.0", "statsmodels": "0.14.4",
                     "scipy": "1.13.1", "matplotlib": "3.9.4"},
        "targets_used_in_this_paper": {
            "active_reflective": "all 6 modules present in both years",
            "sensing_intuitive": "CANONICAL: trained and evaluated on DDD/FFF/GGG only, "
                                 "the modules where both poles exceed 10% of the training "
                                 "labels; quantile cuts fitted on those modules' training "
                                 "rows. This is the ONLY sensing target in the results.",
            "sequential_global": "all 6 modules; a navigation-breadth proxy, NOT the FSLSM "
                                 "understanding dimension",
            "visual_verbal": "demonstration target only - degenerate by construction",
            "sensing_intuitive_modnorm": "retired diagnostic (per-module cuts over "
                                         "all modules). Its rows were removed from the "
                                         "results; it is not quoted anywhere."},
        "superseded": {
            "significance": "the block x seed Wilcoxon (n = 55) was pseudo-replication and "
                            "is kept in significance_tests.csv marked `superseded`; quote "
                            "the seed-averaged block Wilcoxon (n = 11) and the "
                            "learner-clustered bootstrap instead",
            "sensing_all_modules": "every sensing number computed over all six modules is "
                                   "superseded by the canonical DDD/FFF/GGG target; the "
                                   "pre-correction files are in "
                                   "code/results_backup_pre_canonical/"}}}

    # ------------------------------------------------------------------------- dataset
    P["dataset"] = {
        "_source": ["results/build_weekly_log.json", "results/feasibility_summary.json",
                    "results/dataset_log.json", "results/instance_counts.csv"],
        "oulad_vle_rows": bw["studentvle_rows"], "oulad_clicks_total": bw["studentvle_clicks"],
        "clicks_precourse": bw["studentvle_clicks_precourse"],
        "share_clicks_precourse": bw["share_clicks_precourse"],
        "student_presentations_all": fs["student_presentations"],
        "unique_students_all": fs["unique_students"],
        "student_weeks_grid": fs["student_weeks"],
        "share_student_weeks_zero_clicks": fs["share_student_weeks_zero_clicks"],
        "share_with_ge8_active_weeks": fs["share_with_ge8_active_weeks"],
        "cohort_before_cross_year_drop": dl["student_presentations_after_cohort_filter"],
        "students_in_both_years": dl["students_in_both_years"],
        "dropped_cross_year_2014_student_presentations":
            dl["student_presentations_dropped_cross_year_2014"],
        "modelled_student_presentations": dl["weekly_tensor_shape"][0],
        "instances_total": dl["instances"], "instances_per_split": dl["instances_per_split"],
        "labelled_per_target": {k.replace("labelled_", ""): v for k, v in dl.items()
                                if k.startswith("labelled_")},
        "note_on_counts": (f"{dl['student_presentations_after_cohort_filter']} "
                           f"student-presentations pass the cohort filter; "
                           f"{dl['student_presentations_dropped_cross_year_2014']} are then "
                           f"dropped because the learner also appears in 2013, leaving "
                           f"{dl['weekly_tensor_shape'][0]}, which is the number the "
                           f"{dl['instances']} instances are built from")}

    # ---------------------------------------------- labels, class balance, reliability
    P["label_definitions"] = {
        "_source": ["results/dataset_log.json", "results/instance_counts.csv",
                    "results/label_coverage.csv"],
        "cut_points": {"_note": "EMPIRICAL QUANTILE cuts at the 1/3 and 2/3 quantiles of "
                                "the training index, NOT tertiles of the class counts: for "
                                "a degenerate index a cut can land exactly on a pole, so "
                                "the resulting classes are unbalanced",
                       **dl["empirical_quantile_cuts_train_only"]},
        "target_modules": dl["target_modules"],
        "class_balance": cload("instance_counts.csv").to_dict("records"),
        "index_coverage": cload("label_coverage.csv").to_dict("records")}

    rel = cload("reliability.csv")
    P["reliability"] = {
        "_source": "results/reliability.csv",
        "_note": "ICC = 1 - (within-learner variance share). lag-1 r uses ADJACENT weeks "
                 "only. For sensing_intuitive quote the `canonical` scope row: the "
                 "all-module value is inflated by AAA and EEE, where the index is "
                 "constant or near-constant.",
        "rows": rel.to_dict("records"),
        "headline_icc": {r["index"]: r["icc"] for _, r in rel.iterrows()
                         if r["scope"] == ("canonical" if r["index"] == "sensing_intuitive"
                                           else "all_modules")},
        "headline_lag1_r": {r["index"]: r["lag1_pearson_r"] for _, r in rel.iterrows()
                            if r["scope"] == ("canonical" if r["index"] == "sensing_intuitive"
                                              else "all_modules")}}

    ch = cload("label_change_rates.csv")
    tr = cload("transition_summary.csv")
    P["instability"] = {
        "_source": ["results/label_change_rates.csv", "results/transition_summary.csv",
                    "results/fig_stability_<index>.png"],
        "week_to_week_class_change": ch.to_dict("records"),
        "transition_matrices": tr.to_dict("records") if tr is not None else None,
        "share_of_learners_changing_class_at_least_once_three_usable_indices":
            {r["index"]: r["share_students_with_any_change"] for _, r in ch.iterrows()
             if r["index"] in INDICES3}}

    pr = cload("label_probe_r2.csv")
    P["leakage_probe"] = {
        "_source": "results/label_probe_r2.csv",
        "_note": "linear probe fitted on 2013 and scored on 2014: how much of the week-t+1 "
                 "index is predictable from feature blocks at week t. It pre-empts the "
                 "objection that the strict ablation removed the signal by construction - "
                 "there was little to remove.",
        "rows": pr.to_dict("records")}

    # -------------------------------------------------------------------- main results
    P["main_results"] = {
        "_source": "results/table_main.csv",
        "metric": "macro-F1 / balanced accuracy / Cohen kappa / accuracy, mean ± std over "
                  "5 seeds, test = 2014 presentations",
        "by_target": {t: {r.method: dict(
            macro_f1=fmt(r.macro_f1_mean, r.macro_f1_std),
            balanced_acc=fmt(r.bacc_mean, r.bacc_std),
            kappa=fmt(r.kappa_mean, r.kappa_std),
            accuracy=fmt(r.acc_mean, r.acc_std),
            macro_f1_mean=float(r.macro_f1_mean))
            for r in full[full.target == t].itertuples()}
            for t in full.target.unique()}}

    head = []
    for t in INDICES3:
        for m in HEADLINE_METHODS:
            s = full[(full.target == t) & (full.method == m)]
            if not len(s):
                continue
            s = s.iloc[0]
            head.append(dict(index=t, method=m, n_test=int(dl[f"labelled_{t}"]["test"]),
                             modules=" ".join(dl["target_modules"].get(
                                 t, ["AAA", "BBB", "DDD", "EEE", "FFF", "GGG"])),
                             macro_f1=fmt(s.macro_f1_mean, s.macro_f1_std),
                             kappa=fmt(s.kappa_mean, s.kappa_std),
                             accuracy=fmt(s.acc_mean, s.acc_std)))
    head = pd.DataFrame(head)
    head.to_csv(RESULTS_DIR / "table_headline.csv", index=False)
    P["headline_table"] = {"_source": "results/table_headline.csv",
                           "rows": head.to_dict("records")}

    abl = tm[tm["mode"].isin(["family", "family_strict"])]
    P["ablation_feature_family"] = {
        "_source": "results/table_ablation_family.csv",
        "_note": "family = partial (volume aggregates still mix the label family) and is "
                 "shown only as a cautionary example; family_strict is the ablation of "
                 "record. persistence is NOT admissible under either ablation (it uses the "
                 "label family at week t) and appears as a reference row only.",
        "rows": [dict(mode=r.mode, target=r.target, method=r.method,
                      macro_f1=fmt(r.macro_f1_mean, r.macro_f1_std),
                      kappa=fmt(r.kappa_mean, r.kappa_std)) for r in abl.itertuples()]}

    sig = cload("significance_tests.csv")
    P["significance"] = {
        "_source": ["results/significance_tests.csv",
                    "results/significance_bootstrap_draws.csv"],
        "quote_these": sig[sig.status != "superseded"].replace(
            {np.nan: None}).to_dict("records"),
        "superseded_do_not_quote": sig[sig.status == "superseded"].replace(
            {np.nan: None}).to_dict("records")}

    P["clustering_scaling"] = {"_source": "results/clustering_scaling.csv",
                               "rows": cload("clustering_scaling.csv").replace(
                                   {np.nan: None}).to_dict("records")}

    vv = full[full.target == "visual_verbal"]
    P["visual_verbal_pathology"] = {
        "_source": ["results/table_main.csv", "results/label_coverage.csv"],
        "_note": "degenerate label kept only as a demonstration: accuracy near 0.99 while "
                 "macro-F1 stays at chance. Quote the TEST majority share (0.9886) and say "
                 "so; 0.9913 is the all-data label majority rate from label_persistence.csv.",
        "test_majority_share": float(cload("instance_counts.csv").query(
            "target == 'visual_verbal' and split == 'test'").majority_share.iloc[0]),
        "rows": {r.method: dict(accuracy=fmt(r.acc_mean, r.acc_std),
                                macro_f1=fmt(r.macro_f1_mean, r.macro_f1_std),
                                balanced_acc=fmt(r.bacc_mean, r.bacc_std),
                                kappa=fmt(r.kappa_mean, r.kappa_std))
                 for r in vv.itertuples()}}

    P["mapping_disclosure"] = {
        "_source": ["results/mapping_disclosure.csv", "results/mapping_summary.json",
                    "results/index_correlations.csv",
                    "results/index_label_agreement.csv"],
        "summary": jload("mapping_summary.json"),
        "per_activity_type": cload("mapping_disclosure.csv").to_dict("records"),
        "index_correlations": cload("index_correlations.csv").to_dict("records"),
        "index_label_agreement": cload("index_label_agreement.csv").to_dict("records")}

    P["sensing_module_evidence"] = {
        "_source": "results/sensing_module_evidence.csv",
        "_note": "why the canonical sensing target is DDD/FFF/GGG",
        "rows": cload("sensing_module_evidence.csv").to_dict("records")}

    P["shap_rq3"] = {
        "_source": ["results/shap_summary.json", "results/shap_ranking_*.csv",
                    "results/shap_groups_*.csv"],
        "explainer": "exact TreeSHAP on the reported XGBoost models; the LSTM is not "
                     "explained (a DeepExplainer run needs a background-sample "
                     "approximation that is not comparable with exact TreeSHAP)",
        "grouping_note": "course position (week_norm, t_norm) is its own group; the "
                         "`share_under_previous_grouping` column in shap_groups_*.csv shows "
                         "the shares when it is folded back into volume, and "
                         "`share_excl_rare_type_artefacts` excludes rare activity types",
        "by_index": jload("shap_summary.json")}

    rq4 = jload("rq4_summary.json")
    eff = pd.DataFrame(rq4["effect_sizes"])
    P["outcomes_rq4"] = {
        "_source": ["results/rq4_summary.json", "results/rq4_effect_sizes.csv",
                    "results/rq4_logistic_models.csv"],
        "success_definition": rq4["success_definition"],
        "n_student_presentations": rq4["n_student_presentations"],
        "final_result_distribution": rq4["final_result_distribution"],
        "success_rate": rq4["success_rate"],
        "effect_sizes_hedges_g": rq4["effect_sizes"],
        "withdrawn_sensitivity": eff[[c for c in eff.columns if c == "indicator" or
                                      "withdrawn" in c]].to_dict("records"),
        "logistic_odds_ratios": rq4["logistic"],
        "_note": "odds ratios are per 1 SD of the indicator; M1 already includes module "
                 "fixed effects and year. The pred_* arm is confounded (the models lean on "
                 "assessment-calendar features that themselves predict outcomes) and is an "
                 "upper bound; quote the rule_* rows."}

    ls = cload("label_shift_by_module.csv")
    P["label_shift_2013_to_2014"] = {
        "_source": "results/label_shift_by_module.csv",
        "metric": "total variation distance between the 2013 and 2014 class distributions",
        "rows": ls[ls.target.isin(INDICES3)][
            ["target", "code_module", "n_2013", "n_2014", "total_variation_distance",
             "used_in_headline"]].to_dict("records")}

    P["figures"] = {
        "stability_per_index": [f"results/fig_stability_{t}.png" for t in INDICES3],
        "macro_f1_with_persistence_rule": "results/fig_macro_f1_with_persistence.png",
        "shap_beeswarm": [f"results/fig_shap_beeswarm_{t}.png" for t in INDICES3],
        "rq4_odds_ratios": "results/fig_rq4_effects.png",
        "all_at_300_dpi_greyscale_safe": True}

    P["known_issues"] = [
        "Module AAA has no quiz material, so the sensing index is constant there; the "
        "canonical sensing target excludes AAA, BBB and EEE (see sensing_module_evidence).",
        "The >= 8 active weeks cohort filter is computed over the whole presentation and "
        "therefore uses information unavailable at prediction time; it is a retrospective "
        "cohort definition.",
        "All four indices use `oucontent` as a pole, so they are mechanically coupled "
        "(active_reflective vs sequential_global Pearson r = 0.72); this is why the strict "
        "ablation drops every lagged index, and why the indices should not be described as "
        "independent dimensions.",
        "`sequential_global` is a navigation-breadth proxy built largely from activity "
        "types Nazempour assigns to the input dimension; it is not the FSLSM understanding "
        "dimension. `visual_verbal` is our own re-split, not Nazempour's input set.",
        "Rare activity types (sharedsubpage: 152 clicks in all of OULAD) receive spiky SHAP "
        "attributions after within-module standardisation and are flagged in "
        "shap_ranking_*.csv; do not interpret them.",
        "Only the XGBoost models are explained with SHAP; on sensing the best model is the "
        "LSTM.",
        "Two bugs found and fixed before submission: a merge-suffix collision made the persistence "
        "baseline read the week t+1 label (0.781 -> 0.600 accuracy after the fix), and "
        "per-block scores were keyed on the presentation code alone (2 blocks instead of "
        "11).",
        "The first logistic-regression fits did not converge at max_iter=400; all reported "
        "logreg rows come from the max_iter=2000 re-run.",
        "OULAD records daily click sums only: no timestamps, dwell time, within-day order, "
        "forum post-vs-read or question types, so most classic FSLSM indicators are not "
        "computable (listed in docs/PIPELINE.md)."]

    with open(RESULTS_DIR / "paper_numbers.json", "w") as f:
        json.dump(P, f, indent=2, default=str)

    lines = ["# Headline results (macro-F1, mean ± std over 5 seeds, test = 2014)", "",
             "`sensing_intuitive` is the canonical target: trained and evaluated on "
             "DDD/FFF/GGG only. `sequential_global` is a navigation-breadth proxy, not the "
             "FSLSM understanding dimension.", ""]
    for t in head["index"].unique():
        s = head[head["index"] == t]
        lines += [f"## {t}  (modules: {s.modules.iloc[0]}, n_test = {s.n_test.iloc[0]:,})",
                  "", s[["method", "macro_f1", "kappa", "accuracy"]].to_markdown(
                      index=False), ""]
    (RESULTS_DIR / "table_headline.md").write_text("\n".join(lines))
    print("wrote paper_numbers.json, table_headline.csv/.md")
    print(head[["index", "method", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
