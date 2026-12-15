"""Tables for the canonical robustness runs (canon_robust.py).

Reads : results/revision1/canonical/robust/robust_runs_*.csv
        results/mapping_variants_reliability.csv  (label-only, unaffected by the fixes)
Writes: results/revision1/canonical/robust/
          mapping_by_method.csv               mean, sd over 3 seeds per label definition x index x mode x method
          table_mapping_robustness.csv/.md    same criteria as table_mapping_robustness.py
          nulls.csv/.md                       real vs within-learner vs cross-learner shuffle
          prefix_check.csv/.md                prefix cohort (t >= 8) vs retrospective cohort (t >= 8)

Run:  .venv/bin/python revision1/canon_robust_tables.py
"""
import numpy as np
import pandas as pd

import canon_common as C
from table_mapping_robustness import (ABSOLUTE_GAP, CHANGE_FLOOR, COMPETITIVE_RATIO,
                                      ICC_CEILING, ORDER)

D = C.CANON / "robust"


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(D.glob("robust_runs_*.csv"))],
                  ignore_index=True)
    return d.drop_duplicates(["variant", "index", "mode", "cohort", "permute", "method",
                              "seed"], keep="last")


def agg(d):
    return (d.groupby(["variant", "index", "mode", "cohort", "permute", "method"])
            .agg(macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                 kappa=("kappa", "mean"), n_seeds=("seed", "nunique"),
                 n_train=("n_train", "first"), n_test=("n_test", "first"),
                 cut_low=("cut_low", "first"), cut_high=("cut_high", "first"))
            .reset_index())


def main():
    d = load()
    a = agg(d)
    a.to_csv(D / "mapping_by_method.csv", index=False)
    rel = pd.read_csv(C.RESULTS_DIR / "mapping_variants_reliability.csv")
    real = a[a.variant.isin(ORDER)]
    rows = []
    for (v, i), g in real.groupby(["variant", "index"]):
        r = rel[(rel.variant == v) & (rel["index"] == i)].iloc[0]
        row = dict(label_definition=v, index=i, n_test=int(g.n_test.max()),
                   icc=float(r.icc), share_learners_changing_once=float(
                       r.share_students_with_any_change))
        for mode in ("full", "family_strict"):
            s = g[g["mode"] == mode].set_index("method")
            for m in ("majority", "persistence", "xgboost", "lstm"):
                row[f"{m}_{mode}"] = s.macro_f1.get(m, np.nan)
                row[f"{m}_{mode}_sd"] = s.macro_f1_sd.get(m, np.nan)
        best = np.nanmax([row["xgboost_full"], row["lstm_full"]])
        p, mj = row["persistence_full"], row["majority_full"]
        row.update(best_model_full=best, best_minus_persistence=best - p,
                   persistence_over_best=p / best, persistence_minus_majority=p - mj,
                   strict_drop_xgboost=row["xgboost_full"] - row["xgboost_family_strict"],
                   finding1=bool(row["icc"] < ICC_CEILING and
                                 row["share_learners_changing_once"] >= CHANGE_FLOOR),
                   finding2_ratio=bool(p / best >= COMPETITIVE_RATIO and p > mj),
                   finding2_gap=bool(best - p < ABSOLUTE_GAP and p > mj))
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_o"] = t.label_definition.map({v: k for k, v in enumerate(ORDER)})
    t = t.sort_values(["_o", "index"]).drop(columns="_o")
    t.to_csv(D / "table_mapping_robustness.csv", index=False)
    show = ["label_definition", "index", "n_test", "icc", "majority_full",
            "persistence_full", "xgboost_full", "lstm_full", "xgboost_family_strict",
            "lstm_family_strict", "persistence_over_best", "best_minus_persistence",
            "finding1", "finding2_ratio", "finding2_gap"]
    (D / "table_mapping_robustness.md").write_text(
        "# Mapping robustness (canonical; macro-F1 mean over 3 seeds; test = 2014)\n\n" +
        t[show].round(3).to_markdown(index=False) + "\n")

    # ---- nulls: B_ours, full mode, xgboost/persistence/majority
    nl = a[a.variant.str.startswith("B_ours") & (a["mode"] == "full") &
           (a.cohort == "retrospective") & ~a.variant.str.contains(r"t>=")]
    nl = nl.pivot_table(index=["index", "method"], columns="permute",
                        values="macro_f1").reset_index()
    if "within_learner" in nl:
        nl["real_minus_within"] = nl["none"] - nl["within_learner"]
    if "global" in nl:
        nl["real_minus_global"] = nl["none"] - nl["global"]
    nl.to_csv(D / "nulls.csv", index=False)
    (D / "nulls.md").write_text("# Label-shuffle nulls (B_ours labels, 3 seeds)\n\n" +
                                nl.round(4).to_markdown(index=False) + "\n")

    # ---- prefix check
    pf = a[a.variant.str.contains(r"t>=")]
    pf = pf.pivot_table(index=["index", "method"], columns="cohort",
                        values=["macro_f1", "macro_f1_sd", "n_train", "n_test"]).reset_index()
    pf.columns = ["_".join(c).strip("_") for c in pf.columns]
    if {"macro_f1__prefix", "macro_f1_retrospective"} <= set(pf.columns):
        pf["prefix_minus_retrospective"] = pf["macro_f1__prefix"] - pf["macro_f1_retrospective"]
    pf.to_csv(D / "prefix_check.csv", index=False)
    (D / "prefix_check.md").write_text(
        "# Prefix cohort (>= 4 active weeks in weeks 0-7) vs retrospective cohort, both "
        "restricted to forecasts with t >= 8 in every split (3 seeds)\n\n" +
        pf.round(4).to_markdown(index=False) + "\n")
    print(t[show].round(3).to_string(index=False))
    print(nl.round(4).to_string(index=False))
    print(pf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
