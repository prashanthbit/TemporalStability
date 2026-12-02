"""Descriptive tables the manuscript needs: instance counts / class balance per index and
the 2013 -> 2014 label shift per module.

Run:  python paper_stats.py
Out:  results/instance_counts.csv, results/label_shift_by_module.csv
"""
import json

import numpy as np
import pandas as pd

from config import PROC_DIR, RESULTS_DIR
from dataset import TARGET_MODULES, TARGETS
from label_design import INDICES

BIPOLAR_MODULES = ["DDD", "FFF", "GGG"]


def reliability():
    """ICC (1 - within-learner variance share) and lag-1 autocorrelation of each weekly
    index, computed in the same scope the paper reports the index in."""
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    key = ["code_module", "code_presentation", "id_student"]
    out = []
    for idx in INDICES:
        for scope, mods in [("all_modules", None),
                            ("canonical", TARGET_MODULES.get(idx))]:
            if scope == "canonical" and mods is None:
                continue
            d = lab if mods is None else lab[lab.code_module.isin(mods)]
            d = d.loc[d[f"idx_{idx}"].notna(), key + ["week", f"idx_{idx}"]].sort_values(
                key + ["week"])
            g = d.groupby(key, observed=True)[f"idx_{idx}"]
            counts = g.size()
            keep = counts[counts >= 3].index
            dd = d.set_index(key).loc[keep].reset_index()
            gg = dd.groupby(key, observed=True)[f"idx_{idx}"]
            within = float(((dd[f"idx_{idx}"] - gg.transform("mean")) ** 2).mean())
            total = float(((dd[f"idx_{idx}"] - dd[f"idx_{idx}"].mean()) ** 2).mean())
            # lag-1 uses ADJACENT calendar weeks only (week t and t+1), never a pair
            # that spans a gap of undefined weeks
            nxt = g.shift(-1)
            nxt_week = d.groupby(key, observed=True).week.shift(-1)
            m = d[f"idx_{idx}"].notna() & nxt.notna() & (nxt_week == d.week + 1)
            out.append(dict(index=idx, scope=scope,
                            n_student_presentations=int(len(keep)),
                            n_weeks=int(len(dd)),
                            var_total=total, var_within_learner=within,
                            share_variance_within_learner=within / total,
                            icc=1 - within / total,
                            n_consecutive_pairs=int(m.sum()),
                            lag1_pearson_r=float(np.corrcoef(
                                d.loc[m, f"idx_{idx}"], nxt[m])[0, 1]),
                            mean_abs_week_to_week_change=float(
                                (nxt[m] - d.loc[m, f"idx_{idx}"]).abs().mean())))
    df = pd.DataFrame(out)
    df.to_csv(RESULTS_DIR / "reliability.csv", index=False)
    return df


def main():
    rel = reliability()
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    rows, shift = [], []
    cuts = json.load(open(RESULTS_DIR / "dataset_log.json"))[
        "empirical_quantile_cuts_train_only"]
    for tgt in TARGETS:
        col = f"cls_{tgt}"
        d = r[r[col].notna()]
        for split in ["train", "val", "test"]:
            s = d[d.split == split]
            rows.append(dict(target=tgt, split=split,
                             modules=" ".join(sorted(s.code_module.unique())),
                             quantile_cut_low=cuts.get(tgt, [None, None])[0],
                             quantile_cut_high=cuts.get(tgt, [None, None])[1],
                             n_instances=len(s),
                             n_student_presentations=s.sp_index.nunique(),
                             **{f"share_class_{c}": float((s[col] == c).mean())
                                for c in range(3)},
                             majority_share=float(s[col].value_counts(normalize=True).max()
                                                  if len(s) else np.nan)))
        for m, sub in d.groupby("code_module"):
            a = sub[sub.presentation_year == 2013][col]
            b = sub[sub.presentation_year == 2014][col]
            if not len(a) or not len(b):
                continue
            pa = np.array([(a == c).mean() for c in range(3)])
            pb = np.array([(b == c).mean() for c in range(3)])
            shift.append(dict(target=tgt, code_module=m, n_2013=len(a), n_2014=len(b),
                              **{f"share_2013_c{c}": float(pa[c]) for c in range(3)},
                              **{f"share_2014_c{c}": float(pb[c]) for c in range(3)},
                              total_variation_distance=float(np.abs(pa - pb).sum() / 2),
                              used_in_headline=bool(
                                  tgt != "sensing_intuitive" or m in BIPOLAR_MODULES)))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "instance_counts.csv", index=False)
    sh = pd.DataFrame(shift).sort_values(["target", "total_variation_distance"],
                                         ascending=[True, False])
    sh.to_csv(RESULTS_DIR / "label_shift_by_module.csv", index=False)
    print(rel[["index", "scope", "icc", "lag1_pearson_r",
               "mean_abs_week_to_week_change"]].to_string(index=False))
    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(sh[sh.target.isin(["active_reflective", "sensing_intuitive",
                             "sequential_global"])][
        ["target", "code_module", "n_2013", "n_2014", "total_variation_distance"]]
        .to_string(index=False))


if __name__ == "__main__":
    main()
