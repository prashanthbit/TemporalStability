"""Nazempour vs revised activity-to-pole mapping, fitted cut points, ties at the cut
points, per-class counts by year and module, and the 10%-per-pole eligibility rule.

Reads : results/mapping_disclosure.csv, results/activity_type_overall.csv,
        results/label_design_summary.json, results/dataset_log*.json,
        data/processed/model_instances.parquet
        code/results_backup_pre_canonical/sensing_module_diagnostics.csv (check only)
Writes: results/revision1/details/r15_mapping_side_by_side.csv
        results/revision1/details/r15_cut_points.csv
        results/revision1/details/r15_ties.csv
        results/revision1/details/r15_class_counts_by_year_module.csv
        results/revision1/details/r15_sensing_10pct_rule.csv

Run:  cd code && .venv/bin/python revision1/extract_r15_mapping.py
"""
import json

import numpy as np
import pandas as pd

from extract_common import CODE, PROC_DIR, RESULTS_DIR, out
from config import FSLSM_MAPPING
from label_design import INDICES

TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]


def main():
    # ---------------------------------------------------------------- mapping table
    ov = pd.read_csv(RESULTS_DIR / "activity_type_overall.csv").set_index("activity_type")
    rows = []
    for t in ov.index:
        naz = [d for d, ts in FSLSM_MAPPING.items() if t in ts]
        ours = [f"{i}:{'A' if t in s['pole_a'] else 'B'}" for i, s in INDICES.items()
                if t in s["pole_a"] or t in s["pole_b"]]
        rows.append(dict(activity_type=t, clicks_all_oulad=int(ov.loc[t, "clicks"]),
                         share_clicks=float(ov.loc[t, "share_clicks"]),
                         nazempour_dimension=",".join(naz),
                         revised_index_pole=" ".join(ours) if ours else "(unused)",
                         n_revised_indices=len(ours)))
    mp = pd.DataFrame(rows)
    mp.to_csv(out("r15_mapping_side_by_side.csv"), index=False)

    # ---------------------------------------------------------------- cut points
    ld = json.load(open(RESULTS_DIR / "label_design_summary.json"))["tertile_cuts_from_2013"]
    dm = json.load(open(RESULTS_DIR / "dataset_log.json"))["empirical_quantile_cuts_train_only"]
    dp = json.load(open(RESULTS_DIR / "dataset_log_prefix.json"))[
        "empirical_quantile_cuts_train_only"]
    cuts = pd.DataFrame([dict(index=i,
                              descriptive_label_design_low=ld[i][0],
                              descriptive_label_design_high=ld[i][1],
                              modelling_main_low=dm[i][0], modelling_main_high=dm[i][1],
                              modelling_prefix_low=dp[i][0], modelling_prefix_high=dp[i][1])
                         for i in TARGETS])
    cuts.to_csv(out("r15_cut_points.csv"), index=False)

    # ---------------------------------------------------------------- ties and classes
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    ties, cnt = [], []
    for tgt in TARGETS:
        y = r[f"idx_{tgt}"]
        lab = r[f"cls_{tgt}"].notna()
        c = dm[tgt]
        for s in ["train", "val", "test"]:
            m = lab & (r.split == s)
            yy = y[m]
            ties.append(dict(index=tgt, split=s, n_labelled=int(m.sum()),
                             cut_low=c[0], cut_high=c[1],
                             n_exactly_at_cut_low=int((yy == c[0]).sum()),
                             n_exactly_at_cut_high=int((yy == c[1]).sum()),
                             share_at_cut_low=float((yy == c[0]).mean()),
                             share_at_cut_high=float((yy == c[1]).mean()),
                             share_at_minus1=float((yy == -1).mean()),
                             share_at_plus1=float((yy == 1).mean()),
                             share_at_zero=float((yy == 0).mean()),
                             n_distinct_values=int(yy.nunique())))
        g = (r[lab].groupby(["code_module", "presentation_year", "split",
                             f"cls_{tgt}"]).size().unstack(fill_value=0))
        g.columns = [f"class_{int(k)}" for k in g.columns]
        g = g.reset_index()
        g.insert(0, "index", tgt)
        cnt.append(g)
    pd.DataFrame(ties).to_csv(out("r15_ties.csv"), index=False)
    cnt = pd.concat(cnt, ignore_index=True)
    for k in ["class_0", "class_1", "class_2"]:
        cnt[k] = cnt[k].fillna(0).astype(int)
    cnt["n"] = cnt[["class_0", "class_1", "class_2"]].sum(axis=1)
    cnt.to_csv(out("r15_class_counts_by_year_module.csv"), index=False)

    # ---------------------------------------------------------------- 10% rule
    # Reconstructs the pre-canonical sensing label: ALL six modules, cuts at the 1/3, 2/3
    # quantiles of the train-split week-t+1 index; then per module, share of TRAIN-split
    # labelled instances in class 0 (pole-B side) and class 2 (pole-A side).
    y = r.y_sensing_intuitive
    tr = (r.split == "train") & y.notna()
    c_all = y[tr].quantile([1 / 3, 2 / 3]).tolist()
    cls = pd.cut(y, bins=[-np.inf, c_all[0], c_all[1], np.inf], labels=[0, 1, 2]).astype(float)
    rule = []
    for mod, sub in r[tr].groupby("code_module"):
        cc = cls[sub.index]
        rule.append(dict(code_module=mod, denominator_train_split_labelled=int(len(cc)),
                         share_class0_pole_B_side=float((cc == 0).mean()),
                         share_class1=float((cc == 1).mean()),
                         share_class2_pole_A_side=float((cc == 2).mean()),
                         share_index_gt_minus1=float((sub.y_sensing_intuitive > -1).mean()),
                         passes_10pct_both_poles=bool((cc == 0).mean() >= 0.10 and
                                                      (cc == 2).mean() >= 0.10)))
    rule = pd.DataFrame(rule)
    rule["all_module_cuts"] = str([round(x, 4) for x in c_all])
    bk = CODE / "results_backup_pre_canonical" / "sensing_module_diagnostics.csv"
    if bk.exists():
        b = pd.read_csv(bk)
        b = b[b.target == "sensing_intuitive"].set_index("code_module")
        rule["backup_train_share_c0"] = rule.code_module.map(b.train_share_c0)
        rule["backup_train_share_c2"] = rule.code_module.map(b.train_share_c2)
        rule["backup_n_train"] = rule.code_module.map(b.n_train)
    rule.to_csv(out("r15_sensing_10pct_rule.csv"), index=False)

    pd.set_option("display.width", 250)
    print(mp.to_string(index=False))
    print(cuts.to_string(index=False))
    print(pd.DataFrame(ties).round(4).to_string(index=False))
    print(cnt[cnt["index"] != "visual_verbal"].groupby(["index", "split"])[
        ["class_0", "class_1", "class_2", "n"]].sum())
    print(rule.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
