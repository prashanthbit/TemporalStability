"""Robustness of the paper's two central findings to the activity-type -> label mapping.

The referee objection this answers is: "your instability result is an artefact of your own
activity-type mapping". Four INDEPENDENT label definitions are built over exactly the same
weekly OULAD grid, the same cohort, the same 2013 -> 2014 split and the same cut-point rule:

  A_nazempour   Nazempour & Darabi (2023) Table 2 EXACTLY as published: one feature per
                FSLSM dimension = the sum of the student's visits to the activity types
                assigned to that dimension, normalised. Their paper gives no poles, so the
                published construction is a SHARE, idx = dim_clicks / clicks_total in the
                week. `understanding` is included here for completeness and is degenerate.
  B_ours        the paper's four bipolar indices (label_design.INDICES), unchanged.
  C_datadriven  a grouping of the 20 activity types learnt from the co-occurrence
                (correlation) structure of weekly clicks, FITTED ON 2013 PRESENTATIONS
                ONLY, with no theory input. Precedent: Zhang et al. 2023 (Sustainability
                15:8235) group OULAD activity types into four behaviour categories.
                Bipolar indices are formed between pairs of the three largest groups.
  D_twopole     a single coarse contrast, content consumption vs interaction/communication.

Run:  python mapping_variants.py
Out:  results/mapping_variants_definitions.json
      results/mapping_variants_reliability.csv
      ../data/processed/variant_weekly_indices.parquet
"""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from config import ACTIVITY_TYPES, FSLSM_MAPPING, PROC_DIR, RESULTS_DIR, SEED
from label_design import INDICES

KEY = ["code_module", "code_presentation", "id_student"]
TRAIN_YEAR = 2013
N_DATA_GROUPS = 4          # mirrors Zhang et al. 2023's four behaviour categories
MIN_TYPE_SHARE = 0.001     # activity types below 0.1% of 2013 clicks cannot be grouped
                           # by correlation (they are ~constant); listed as excluded
LINKAGE = "ward"           # average/weighted linkage chains everything into one group
                           # on this correlation matrix; ward is the only one of the
                           # four scipy criteria that returns a usable partition

# ----------------------------------------------------------------- variant D (coarse)
# Two poles only. "Interaction/communication" = anything where the learner produces or
# exchanges something (forum, wiki, collaboration tools, quizzes, questionnaires,
# interactive html); "content consumption" = anything where the learner reads or
# navigates material. Assignment is made from the OULAD activity-type descriptions in
# Kuzilek et al. (2017) and does not use any FSLSM claim.
TWOPOLE = dict(
    pole_a=["forumng", "oucollaborate", "ouwiki", "ouelluminate", "glossary",
            "htmlactivity", "quiz", "externalquiz", "questionnaire"],
    pole_b=["oucontent", "resource", "url", "page", "subpage", "folder", "homepage",
            "dataplus", "dualpane", "repeatactivity", "sharedsubpage"])


# --------------------------------------------------------------------------- builders
def _bipolar(w, pole_a, pole_b):
    a = w[[f"clicks_{t}" for t in pole_a]].sum(axis=1)
    b = w[[f"clicks_{t}" for t in pole_b]].sum(axis=1)
    den = a + b
    return np.where(den > 0, (a - b) / den.replace(0, np.nan), np.nan)


def _share(w, types):
    a = w[[f"clicks_{t}" for t in types]].sum(axis=1)
    tot = w["clicks_total"]
    return np.where(tot > 0, a / tot.replace(0, np.nan), np.nan)


def fit_datadriven_groups(w):
    """Hierarchical grouping of the activity types from the correlation structure of
    weekly log-click vectors on 2013 presentations only. No test data, no theory.

    Types below MIN_TYPE_SHARE of the 2013 clicks are excluded: they are nearly constant,
    their correlations with everything are ~0 and every linkage criterion isolates them
    as singletons (verified; the list is written to the definitions JSON)."""
    tr = w[(w.presentation_year == TRAIN_YEAR) & (w.clicks_total > 0)]
    tot = tr[[f"clicks_{t}" for t in ACTIVITY_TYPES]].sum()
    share = tot / tot.sum()
    keep = [t for t in ACTIVITY_TYPES if share[f"clicks_{t}"] >= MIN_TYPE_SHARE]
    dropped = {t: float(share[f"clicks_{t}"]) for t in ACTIVITY_TYPES if t not in keep}
    X = np.log1p(tr[[f"clicks_{t}" for t in keep]].to_numpy(float))
    R = np.nan_to_num(np.corrcoef(X, rowvar=False), nan=0.0)
    D = 1.0 - R
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method=LINKAGE)
    lab = fcluster(Z, t=N_DATA_GROUPS, criterion="maxclust")
    groups = {}
    for t, g in zip(keep, lab):
        groups.setdefault(int(g), []).append(t)
    vol = {g: float(sum(share[f"clicks_{t}"] for t in ts)) for g, ts in groups.items()}
    order = sorted(groups, key=lambda g: -vol[g])
    named = {f"G{i + 1}": sorted(groups[g]) for i, g in enumerate(order)}
    return named, {f"G{i + 1}": vol[g] for i, g in enumerate(order)}, dropped


def build_variants(w):
    """Return {variant: {index_name: spec}} where spec is a bipolar or a share definition."""
    groups, vol, dropped = fit_datadriven_groups(w)
    dd = {f"dd_share_{g}": dict(kind="share", types=ts) for g, ts in groups.items()}
    big = [g for g in groups if vol[g] >= 0.01]        # >= 1% of the 2013 clicks
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            dd[f"dd_{big[i]}_vs_{big[j]}"] = dict(kind="bipolar", pole_a=groups[big[i]],
                                                  pole_b=groups[big[j]])
    variants = {
        "A_nazempour": {f"naz_{d}": dict(kind="share", types=list(ts))
                        for d, ts in FSLSM_MAPPING.items()},
        "B_ours": {k: dict(kind="bipolar", pole_a=list(v["pole_a"]),
                           pole_b=list(v["pole_b"])) for k, v in INDICES.items()},
        "C_datadriven": dd,
        "D_twopole": {"consumption_vs_interaction":
                      dict(kind="bipolar", pole_a=list(TWOPOLE["pole_a"]),
                           pole_b=list(TWOPOLE["pole_b"]))},
    }
    meta = dict(datadriven_groups=groups, datadriven_group_2013_click_share=vol,
                datadriven_types_excluded_below_share=dropped,
                min_type_share=MIN_TYPE_SHARE, linkage=LINKAGE,
                n_datadriven_groups=N_DATA_GROUPS, seed=SEED,
                fitted_on="2013 presentations only, active weeks only")
    return variants, meta


# Indices carried into the forecasting grid. The rest are reported in the reliability
# table only, because they are degenerate by construction (see the `note` column):
# naz_understanding    161 clicks in all of OULAD
# visual_verbal        99% of weeks in one class (the paper's demonstration target)
# dd_share_G3/G4       the two smallest data-driven groups, < 1% of the 2013 clicks
MODEL_INDICES = {
    "A_nazempour": ["naz_processing", "naz_perception", "naz_input"],
    "B_ours": ["active_reflective", "sensing_intuitive", "sequential_global"],
    "C_datadriven": ["dd_share_G1", "dd_share_G2", "dd_G1_vs_G2"],
    "D_twopole": ["consumption_vs_interaction"],
}


def index_types(spec):
    return list(spec["types"]) if spec["kind"] == "share" else list(spec["pole_a"]) + list(spec["pole_b"])


def compute_index(w, spec):
    return _share(w, spec["types"]) if spec["kind"] == "share" else _bipolar(
        w, spec["pole_a"], spec["pole_b"])


# --------------------------------------------------------------------- shared helpers
def cut3(s, cuts):
    """Same rule as dataset._cut: 3 classes at the empirical 1/3 and 2/3 quantiles of the
    training rows; if the two cuts coincide (degenerate index) fall back to sign."""
    if len(set(np.round(cuts, 10))) < 2:      # degenerate index -> sign-based classes
        return pd.Series(np.where(s.isna(), np.nan,
                                  np.where(s < 0, 0.0, np.where(s == 0, 1.0, 2.0))),
                         index=s.index)
    return pd.cut(s, bins=[-np.inf, cuts[0], cuts[1], np.inf],
                  labels=[0, 1, 2]).astype(float)


def weekly_frame():
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    w["presentation_year"] = w.code_presentation.str[:4].astype(int)
    return w.sort_values(KEY + ["week"]).reset_index(drop=True)


def reliability_rows(w, variants):
    """ICC / within-learner variance share / lag-1 r / class-change rate, computed for
    every variant index with exactly the code path paper_stats.reliability uses, so that
    variant B reproduces the numbers already in the paper."""
    out = []
    for vname, spec_map in variants.items():
        for iname, spec in spec_map.items():
            col = w[f"vidx_{vname}__{iname}"]
            d = w.loc[col.notna(), KEY + ["week", "presentation_year"]].copy()
            d["v"] = col[col.notna()]
            if len(d) < 1000:
                continue
            g = d.groupby(KEY, observed=True)["v"]
            counts = g.size()
            keep = counts[counts >= 3].index
            dd = d.set_index(KEY).loc[keep].reset_index()
            gg = dd.groupby(KEY, observed=True)["v"]
            within = float(((dd.v - gg.transform("mean")) ** 2).mean())
            total = float(((dd.v - dd.v.mean()) ** 2).mean())
            nxt = g.shift(-1)
            nxt_week = d.groupby(KEY, observed=True).week.shift(-1)
            m = d.v.notna() & nxt.notna() & (nxt_week == d.week + 1)
            cuts = d.loc[d.presentation_year == TRAIN_YEAR, "v"].quantile(
                [1 / 3, 2 / 3]).tolist()
            cls = cut3(d.v, cuts)
            d["_cls"] = cls
            nxt_cls = d.groupby(KEY, observed=True)._cls.shift(-1)
            mc = d._cls.notna() & nxt_cls.notna() & (nxt_week == d.week + 1)
            changed = (d.loc[mc, "_cls"] != nxt_cls[mc]).astype(float)
            per_student = (d.assign(_ch=np.where(mc, (d._cls != nxt_cls).astype(float),
                                                 np.nan))
                           .groupby(KEY, observed=True)._ch.mean().dropna())
            maj = float(nxt_cls[mc].value_counts(normalize=True).max())
            out.append(dict(
                variant=vname, index=iname, kind=spec["kind"],
                n_activity_types=len(index_types(spec)),
                n_student_presentations=int(len(keep)), n_student_weeks=int(len(dd)),
                var_total=total, var_within_learner=within,
                share_variance_within_learner=within / total, icc=1 - within / total,
                n_consecutive_pairs=int(m.sum()),
                lag1_pearson_r=float(np.corrcoef(d.loc[m, "v"], nxt[m])[0, 1]),
                mean_abs_week_to_week_change=float((nxt[m] - d.loc[m, "v"]).abs().mean()),
                quantile_cut_low=cuts[0], quantile_cut_high=cuts[1],
                share_pairs_class_changed=float(changed.mean()),
                share_students_with_any_change=float((per_student > 0).mean()),
                median_student_change_rate=float(per_student.median()),
                naive_majority_class_share=maj,
                naive_persistence_accuracy=float(1 - changed.mean())))
    return pd.DataFrame(out)


def main():
    w = weekly_frame()
    variants, meta = build_variants(w)
    for vname, spec_map in variants.items():
        for iname, spec in spec_map.items():
            w[f"vidx_{vname}__{iname}"] = compute_index(w, spec)

    cols = KEY + ["week"] + [c for c in w.columns if c.startswith("vidx_")]
    w[cols].to_parquet(PROC_DIR / "variant_weekly_indices.parquet", index=False)

    rel = reliability_rows(w, variants)
    rel.to_csv(RESULTS_DIR / "mapping_variants_reliability.csv", index=False)

    defs = {"variants": {v: {i: s for i, s in m.items()} for v, m in variants.items()},
            "datadriven_fit": meta,
            "note": ("A_nazempour reproduces Table 2 of Nazempour & Darabi (2023) as a "
                     "per-week share of clicks, which is the construction their paper "
                     "describes (one summed, normalised feature per dimension, no poles). "
                     "C_datadriven is fitted on 2013 presentations only. All four use the "
                     "same 1/3 and 2/3 empirical quantile cut rule and the same weekly "
                     "grid.")}
    with open(RESULTS_DIR / "mapping_variants_definitions.json", "w") as f:
        json.dump(defs, f, indent=2)

    print(json.dumps(meta["datadriven_groups"], indent=1))
    print(rel[["variant", "index", "icc", "share_variance_within_learner",
               "share_pairs_class_changed", "share_students_with_any_change",
               "naive_persistence_accuracy", "naive_majority_class_share"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
