"""Mapping disclosure: exactly how our four bipolar indices differ from the Nazempour &
Darabi (2023) Table 2 mapping, plus how strongly the indices are coupled to each other.

The paper must disclose (a) that activity types Nazempour assigns to the INPUT dimension
were moved into our navigation-breadth index, (b) that `visual_verbal` is our own re-split
and not Nazempour's input set, and (c) that all four indices use `oucontent` as a pole,
which is why the strict ablation has to drop every lagged index.

Run:  python index_relations.py
Out:  results/mapping_disclosure.csv, results/index_correlations.csv,
      results/index_label_agreement.csv, results/mapping_summary.json
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from config import ACTIVITY_TYPES, FSLSM_MAPPING, PROC_DIR, RESULTS_DIR
from label_design import INDICES

NAZ_DIM = {t: d for d, ts in FSLSM_MAPPING.items() for t in ts}


def main():
    rows = []
    for t in ACTIVITY_TYPES:
        ours = [f"{name}:{'A' if t in spec['pole_a'] else 'B'}"
                for name, spec in INDICES.items()
                if t in spec["pole_a"] or t in spec["pole_b"]]
        naz = NAZ_DIM.get(t, "-")
        same_family = {"processing": "active_reflective", "perception": "sensing_intuitive",
                       "input": "visual_verbal", "understanding": "(dropped)"}
        expected = same_family.get(naz, "-")
        used_in = [o.split(":")[0] for o in ours]
        rows.append(dict(
            activity_type=t, nazempour_dimension=naz,
            nazempour_counterpart_index=expected,
            our_indices=" ".join(ours) if ours else "(unused)",
            moved_to_navigation_breadth=bool("sequential_global" in used_in),
            changed_vs_nazempour=bool(expected not in used_in),
            n_our_indices_using_it=len(used_in)))
    m = pd.DataFrame(rows).sort_values(
        ["changed_vs_nazempour", "nazempour_dimension", "activity_type"],
        ascending=[False, True, True])
    m.to_csv(RESULTS_DIR / "mapping_disclosure.csv", index=False)

    shared = [t for t in ACTIVITY_TYPES
              if sum(t in s["pole_a"] or t in s["pole_b"] for s in INDICES.values()) >= 2]
    in_all4 = [t for t in ACTIVITY_TYPES
               if all(t in s["pole_a"] or t in s["pole_b"] for s in INDICES.values())]
    moved = m[m.moved_to_navigation_breadth & (m.nazempour_dimension == "input")
              ].activity_type.tolist()

    # ---------------------------------------------------- coupling between the indices
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    cor = []
    for a, b in combinations(INDICES, 2):
        d = lab[[f"idx_{a}", f"idx_{b}"]].dropna()
        shared_types = ((set(INDICES[a]["pole_a"]) | set(INDICES[a]["pole_b"])) &
                        (set(INDICES[b]["pole_a"]) | set(INDICES[b]["pole_b"])))
        cor.append(dict(index_a=a, index_b=b, n_weeks_both_defined=len(d),
                        pearson_r=float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]),
                        spearman_r=float(d.corr(method="spearman").iloc[0, 1]),
                        shared_activity_types=" ".join(sorted(shared_types)),
                        n_shared_activity_types=len(shared_types)))
    cor = pd.DataFrame(cor)
    cor.to_csv(RESULTS_DIR / "index_correlations.csv", index=False)

    agr = []
    for a, b in combinations(INDICES, 2):
        d = lab[[f"cls_{a}", f"cls_{b}"]].dropna()
        if not len(d):
            continue
        x, y = d.iloc[:, 0].to_numpy(int), d.iloc[:, 1].to_numpy(int)
        obs = float((x == y).mean())
        px = np.bincount(x, minlength=3) / len(x)
        py = np.bincount(y, minlength=3) / len(y)
        exp = float((px * py).sum())
        tab = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                tab[i, j] = ((x == i) & (y == j)).sum()
        chi2 = ((tab - np.outer(tab.sum(1), tab.sum(0)) / tab.sum()) ** 2 /
                np.maximum(np.outer(tab.sum(1), tab.sum(0)) / tab.sum(), 1e-9)).sum()
        agr.append(dict(index_a=a, index_b=b, n=len(d), observed_agreement=obs,
                        chance_agreement=exp,
                        cohens_kappa=float((obs - exp) / (1 - exp)),
                        cramers_v=float(np.sqrt(chi2 / (len(d) * 2)))))
    pd.DataFrame(agr).to_csv(RESULTS_DIR / "index_label_agreement.csv", index=False)

    summary = dict(
        n_activity_types=len(ACTIVITY_TYPES),
        n_changed_vs_nazempour=int(m.changed_vs_nazempour.sum()),
        nazempour_input_types_moved_to_navigation_breadth=moved,
        activity_types_used_by_two_or_more_of_our_indices=shared,
        activity_types_used_by_all_four_indices=in_all4,
        note=("Nazempour Table 2 gives one aggregate per dimension with no poles. We (i) "
              "dropped `understanding` (161 clicks in all of OULAD), (ii) built a "
              "navigation-breadth index from activity types Nazempour assigns to INPUT, "
              "and (iii) re-split the remaining input types into our own visual_verbal "
              "index, which is therefore OUR construction, not Nazempour's. Because every "
              "index uses `oucontent` as a pole, the indices are mechanically coupled and "
              "the strict ablation has to drop all lagged indices, not just the target's."),
        index_pole_sets={k: {"pole_a": v["pole_a"], "pole_b": v["pole_b"]}
                         for k, v in INDICES.items()},
        nazempour_table2=FSLSM_MAPPING)
    with open(RESULTS_DIR / "mapping_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(m.to_string(index=False))
    print()
    print(cor.to_string(index=False))
    print()
    print(json.dumps({k: summary[k] for k in
                      ["n_changed_vs_nazempour",
                       "nazempour_input_types_moved_to_navigation_breadth",
                       "activity_types_used_by_all_four_indices"]}, indent=1))


if __name__ == "__main__":
    main()
