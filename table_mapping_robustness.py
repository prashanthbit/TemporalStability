"""Assemble the mapping-robustness table and its verdict.

Inputs : results/mapping_variants_reliability.csv  (python mapping_variants.py)
         results/mapping_robustness_runs*.csv      (./run_mapping_robustness.sh)
Outputs: results/table_mapping_robustness.csv  -- one row per (label definition, index)
         results/table_mapping_robustness.md
         results/table_permutation_null.csv
         results/mapping_robustness_verdict.json

Two pre-registered criteria, applied identically to all four label definitions:

  FINDING 1 (within-learner instability) holds if ICC < 0.50 AND at least half of the
            learners change indicator class at least once.
  FINDING 2 (persistence is a competitive baseline) holds if copy-the-previous-week
            scores at least 90% of the best model's macro-F1 AND beats the majority rule.

Run:  python table_mapping_robustness.py
"""
import glob
import json

import numpy as np
import pandas as pd

from config import RESULTS_DIR

ICC_CEILING = 0.50
CHANGE_FLOOR = 0.50
COMPETITIVE_RATIO = 0.90
ABSOLUTE_GAP = 0.10          # second form of criterion 2, in macro-F1 points
ORDER = ["A_nazempour", "B_ours", "C_datadriven", "D_twopole"]
METHODS = ["majority", "persistence", "xgboost", "lstm"]


def load_runs():
    files = [f for f in glob.glob(str(RESULTS_DIR / "mapping_robustness_runs*.csv"))
             if "_check" not in f]
    if not files:
        raise SystemExit("no mapping_robustness_runs*.csv -- run ./run_mapping_robustness.sh")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return d.drop_duplicates(["variant", "index", "mode", "cohort", "permute", "method",
                              "seed"], keep="last")


def main():
    runs = load_runs()
    rel = pd.read_csv(RESULTS_DIR / "mapping_variants_reliability.csv")
    real = runs[(runs.permute == "none") & (runs.cohort == "retrospective")]

    agg = (real.groupby(["variant", "index", "mode", "method"])
           .agg(macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                kappa=("kappa", "mean"), n_seeds=("seed", "nunique"),
                n_test=("n_test", "first")).reset_index())
    agg.to_csv(RESULTS_DIR / "mapping_robustness_by_method.csv", index=False)

    rows = []
    for (v, i), g in agg.groupby(["variant", "index"]):
        r = rel[(rel.variant == v) & (rel["index"] == i)]
        row = dict(label_definition=v, index=i,
                   n_test_instances=int(g.n_test.max()), n_seeds=int(g.n_seeds.max()))
        if len(r):
            r = r.iloc[0]
            row.update(icc=float(r.icc),
                       share_variance_within_learner=float(
                           r.share_variance_within_learner),
                       lag1_pearson_r=float(r.lag1_pearson_r),
                       class_change_rate=float(r.share_pairs_class_changed),
                       share_learners_changing_once=float(
                           r.share_students_with_any_change))
        for mode in ["full", "family_strict"]:
            sub = g[g["mode"] == mode].set_index("method")
            for m in METHODS:
                row[f"{m}_f1_{mode}"] = (float(sub.loc[m, "macro_f1"])
                                         if m in sub.index else np.nan)
                row[f"{m}_sd_{mode}"] = (float(sub.loc[m, "macro_f1_sd"])
                                         if m in sub.index else np.nan)
        best = np.nanmax([row.get("xgboost_f1_full", np.nan),
                          row.get("lstm_f1_full", np.nan)])
        pers = row.get("persistence_f1_full", np.nan)
        maj = row.get("majority_f1_full", np.nan)
        row["best_model_f1_full"] = best
        row["best_minus_persistence"] = best - pers
        row["persistence_over_best_ratio"] = pers / best if best else np.nan
        row["persistence_minus_majority"] = pers - maj
        row["strict_ablation_drop_xgboost"] = (row.get("xgboost_f1_full", np.nan)
                                               - row.get("xgboost_f1_family_strict",
                                                         np.nan))
        row["finding1_instability"] = bool(
            row.get("icc", 1) < ICC_CEILING
            and row.get("share_learners_changing_once", 0) >= CHANGE_FLOOR)
        row["finding2_persistence_competitive"] = bool(
            row["persistence_over_best_ratio"] >= COMPETITIVE_RATIO
            and row["persistence_minus_majority"] > 0)
        # the ratio criterion is strict when the absolute scores are low, so the same
        # question is also asked in macro-F1 points
        row["finding2b_gap_below_0.10"] = bool(
            row["best_minus_persistence"] < ABSOLUTE_GAP
            and row["persistence_minus_majority"] > 0)
        rows.append(row)

    t = pd.DataFrame(rows)
    t["_o"] = t.label_definition.map({v: i for i, v in enumerate(ORDER)})
    t = t.sort_values(["_o", "index"]).drop(columns="_o").reset_index(drop=True)
    t.to_csv(RESULTS_DIR / "table_mapping_robustness.csv", index=False)

    show = t[["label_definition", "index", "n_test_instances", "icc",
              "share_variance_within_learner", "class_change_rate",
              "share_learners_changing_once", "majority_f1_full",
              "persistence_f1_full", "xgboost_f1_full", "lstm_f1_full",
              "xgboost_f1_family_strict", "lstm_f1_family_strict",
              "persistence_over_best_ratio", "best_minus_persistence",
              "persistence_minus_majority", "finding1_instability",
              "finding2_persistence_competitive", "finding2b_gap_below_0.10"]].round(3)
    with open(RESULTS_DIR / "table_mapping_robustness.md", "w") as f:
        f.write("# Mapping robustness (macro-F1, mean over 3 seeds, test = 2014)\n\n")
        f.write("All four label definitions share one cohort, split, feature set, "
                "cut-point rule and seed set; only the activity-type -> label mapping "
                "changes. `family_strict` is the ablation that removes the label's own "
                "activity types and every aggregate that mixes activity families.\n\n")
        f.write(show.to_markdown(index=False))
        f.write("\n")

    # ------------------------------------------------------------- permutation nulls
    nulls = runs[runs.permute != "none"]
    if len(nulls):
        n = (nulls.groupby(["variant", "index", "mode", "permute", "method"])
             .macro_f1.agg(["mean", "std"]).reset_index()
             .rename(columns={"mean": "macro_f1", "std": "macro_f1_sd"}))
        ref = agg[agg["mode"] == "full"].rename(columns={"macro_f1": "macro_f1_real"})
        n = n.merge(ref[["index", "mode", "method", "macro_f1_real"]],
                    on=["index", "mode", "method"], how="left")
        n["macro_f1_minus_real"] = n.macro_f1 - n.macro_f1_real
        n.to_csv(RESULTS_DIR / "table_permutation_null.csv", index=False)

    v = dict(
        criteria=dict(icc_ceiling=ICC_CEILING, change_floor=CHANGE_FLOOR,
                      competitive_ratio=COMPETITIVE_RATIO, absolute_gap=ABSOLUTE_GAP),
        n_label_definitions=int(t.label_definition.nunique()),
        n_indices=int(len(t)),
        finding1_holds_for=int(t.finding1_instability.sum()),
        finding2_holds_for=int(t.finding2_persistence_competitive.sum()),
        finding2b_gap_below_0_10_holds_for=int(t["finding2b_gap_below_0.10"].sum()),
        persistence_beats_majority_for=int((t.persistence_minus_majority > 0).sum()),
        best_minus_persistence_range=[float(t.best_minus_persistence.min()),
                                      float(t.best_minus_persistence.max())],
        persistence_minus_majority_range=[float(t.persistence_minus_majority.min()),
                                          float(t.persistence_minus_majority.max())],
        strict_ablation_drop_xgboost_range=[
            float(t.strict_ablation_drop_xgboost.min()),
            float(t.strict_ablation_drop_xgboost.max())],
        finding1_fails_for=t.loc[~t.finding1_instability,
                                 ["label_definition", "index"]].to_dict("records"),
        finding2_fails_for=t.loc[~t.finding2_persistence_competitive,
                                 ["label_definition", "index"]].to_dict("records"),
        icc_range=[float(t.icc.min()), float(t.icc.max())],
        class_change_rate_range=[float(t.class_change_rate.min()),
                                 float(t.class_change_rate.max())],
        persistence_over_best_range=[float(t.persistence_over_best_ratio.min()),
                                     float(t.persistence_over_best_ratio.max())],
        best_model_f1_range=[float(t.best_model_f1_full.min()),
                             float(t.best_model_f1_full.max())])
    with open(RESULTS_DIR / "mapping_robustness_verdict.json", "w") as f:
        json.dump(v, f, indent=2)
    print(show.to_string(index=False))
    print()
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
