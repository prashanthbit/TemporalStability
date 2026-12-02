"""Stage 3, step 3: diagnostics for the weekly FSLSM labelling scheme.

Answers, with numbers, the question "can we build a week-t+1 label that is NOT
computable from the week-<= t inputs?" and "how strong is the trivial persistence
baseline?".  No model is trained here: the only fitted object is a plain OLS linear
probe used as a descriptive upper/lower bound, fitted on 2013 presentations and
scored on 2014 presentations so that the number is not an in-sample artefact.

Inputs  : data/processed/weekly_activity.parquet
Outputs : data/processed/weekly_labels.parquet
          code/results/label_coverage.csv
          code/results/label_persistence.csv
          code/results/label_probe_r2.csv
          code/results/label_design_summary.json

Run:  python code/label_design.py
"""
import json

import numpy as np
import pandas as pd

from config import PROC_DIR, RESULTS_DIR, SEED

rng = np.random.default_rng(SEED)
KEY = ["code_module", "code_presentation", "id_student"]

# Bipolar candidate indices. Each pole is a DISJOINT set of activity types within the
# dimension; the index is (pole_a - pole_b) / (pole_a + pole_b) in [-1, 1].
# Sources: Graf et al. 2009 / Garcia et al. 2007 behaviour patterns, restricted to what
# OULAD records; Nazempour & Darabi 2023 Table 2 assigns the same types to dimensions
# but without poles.
INDICES = {
    "active_reflective": dict(
        pole_a=["forumng", "oucollaborate", "ouwiki", "glossary", "htmlactivity"],
        pole_b=["oucontent", "resource"]),
    "sensing_intuitive": dict(
        pole_a=["quiz", "externalquiz", "questionnaire"],
        pole_b=["oucontent"]),
    "visual_verbal": dict(
        pole_a=["dataplus", "dualpane", "ouelluminate", "oucollaborate"],
        pole_b=["forumng", "glossary", "oucontent"]),
    "sequential_global": dict(
        pole_a=["homepage", "subpage", "folder", "page"],       # overview / jumping
        pole_b=["oucontent", "resource", "url"]),               # linear content
}


def build_labels(w):
    out = w[KEY + ["week", "clicks_total", "active_week", "n_sites", "n_new_sites",
                   "n_repeat_sites", "n_active_days", "n_types_used", "n_events",
                   "submitted_this_week", "mean_days_early", "assessment_due_this_week"]].copy()
    for name, spec in INDICES.items():
        a = w[[f"clicks_{t}" for t in spec["pole_a"]]].sum(axis=1)
        b = w[[f"clicks_{t}" for t in spec["pole_b"]]].sum(axis=1)
        den = a + b
        out[f"{name}_a"] = a
        out[f"{name}_b"] = b
        out[f"idx_{name}"] = np.where(den > 0, (a - b) / den.replace(0, np.nan), np.nan)
    return out


def tertile_classes(s, cuts):
    """3-class discretisation. If the index is so degenerate that the 1/3 and 2/3
    quantiles coincide (one pole has almost no clicks) fall back to the sign of the
    index, and flag it."""
    if len(set(np.round(cuts, 10))) < 2:
        return pd.Series(np.where(s.isna(), np.nan, np.where(s < 0, 0.0, np.where(s == 0, 1.0, 2.0))),
                         index=s.index), True
    return pd.cut(s, bins=[-np.inf, cuts[0], cuts[1], np.inf],
                  labels=[0, 1, 2]).astype("float"), False


def main():
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    lab = build_labels(w)
    lab["year"] = lab.code_presentation.str[:4].astype(int)
    lab = lab.sort_values(KEY + ["week"]).reset_index(drop=True)
    g = lab.groupby(KEY, observed=True)

    S = {"seed": SEED, "indices": {k: v for k, v in INDICES.items()}}
    n_active = int(lab.active_week.sum())
    S["active_student_weeks"] = n_active

    # ---------------------------------------------------------------- label coverage
    cov = []
    for name in INDICES:
        idx = lab[f"idx_{name}"]
        defined = idx.notna()
        both_poles = (lab[f"{name}_a"] > 0) & (lab[f"{name}_b"] > 0)
        cov.append(dict(
            index=name,
            student_weeks_defined=int(defined.sum()),
            share_of_active_weeks_defined=float(defined.sum() / n_active),
            student_weeks_both_poles=int(both_poles.sum()),
            share_of_active_weeks_both_poles=float(both_poles.sum() / n_active),
            share_defined_at_pole_a_extreme=float((idx[defined] == 1).mean()),
            share_defined_at_pole_b_extreme=float((idx[defined] == -1).mean()),
            mean_index=float(idx.mean()), std_index=float(idx.std()),
            n_students_defined=int(lab.loc[defined, KEY].drop_duplicates().shape[0])))
    cov = pd.DataFrame(cov)
    cov.to_csv(RESULTS_DIR / "label_coverage.csv", index=False)

    # -------------------------------------------- persistence / trivial baseline power
    # tertile cut points are taken from 2013 presentations only (no test data in tuning)
    train = lab[lab.year == 2013]
    pers, cuts_all = [], {}
    for name in INDICES:
        cuts = train[f"idx_{name}"].quantile([1 / 3, 2 / 3]).tolist()
        cuts_all[name] = cuts
        lab[f"cls_{name}"], degenerate = tertile_classes(lab[f"idx_{name}"], cuts)
        S.setdefault("degenerate_tertiles", {})[name] = bool(degenerate)
        nxt_idx = g[f"idx_{name}"].shift(-1)
        nxt_cls = g[f"cls_{name}"].shift(-1)
        m = lab[f"idx_{name}"].notna() & nxt_idx.notna()
        if m.sum() < 100:
            pers.append(dict(index=name, n_consecutive_pairs=int(m.sum()),
                             lag1_pearson_r=np.nan, persistence_accuracy=np.nan,
                             majority_class_rate=np.nan))
            continue
        pers.append(dict(
            index=name, n_consecutive_pairs=int(m.sum()),
            lag1_pearson_r=float(np.corrcoef(lab.loc[m, f"idx_{name}"], nxt_idx[m])[0, 1]),
            persistence_accuracy=float((lab.loc[m, f"cls_{name}"] == nxt_cls[m]).mean()),
            majority_class_rate=float(nxt_cls[m].value_counts(normalize=True).max()),
            mean_abs_week_to_week_change=float((nxt_idx[m] - lab.loc[m, f"idx_{name}"]).abs().mean())))
    pd.DataFrame(pers).to_csv(RESULTS_DIR / "label_persistence.csv", index=False)
    S["tertile_cuts_from_2013"] = cuts_all

    # ------------------------------------------------- linear probe: what can predict?
    # Feature blocks at week t.  "own" = the index itself (same activity types as the
    # label family); "volume" = totals that mix all types; "disjoint" = only activity
    # types that do NOT enter that index, plus assessment timing.
    lab["log_clicks"] = np.log1p(lab.clicks_total)
    lab["log_sites"] = np.log1p(lab.n_sites)
    probe_rows = []
    all_types = [c[len("clicks_"):] for c in w.columns if c.startswith("clicks_")]
    for name, spec in INDICES.items():
        used = set(spec["pole_a"]) | set(spec["pole_b"])
        disj_types = [t for t in all_types if t not in used]
        if not disj_types:
            continue
        df = lab.copy()
        for t in disj_types:
            df[f"c_{t}"] = np.log1p(w.sort_values(KEY + ["week"]).reset_index(drop=True)[f"clicks_{t}"])
        gg = df.groupby(KEY, observed=True)
        y = gg[f"idx_{name}"].shift(-1)          # label at t+1
        blocks = {
            "own_index_t": [f"idx_{name}"],
            "disjoint_types_t": [f"c_{t}" for t in disj_types],
            "disjoint_plus_assessment_t": [f"c_{t}" for t in disj_types] +
                                          ["submitted_this_week", "assessment_due_this_week",
                                           "week"],
            "disjoint_plus_volume_t": [f"c_{t}" for t in disj_types] +
                                      ["log_clicks", "log_sites", "n_active_days",
                                       "n_types_used", "n_new_sites", "n_repeat_sites"],
            "all_t_including_own": [f"idx_{name}", "log_clicks", "log_sites",
                                    "n_active_days", "n_types_used", "n_new_sites",
                                    "n_repeat_sites", "submitted_this_week", "week"] +
                                   [f"c_{t}" for t in disj_types],
        }
        for bname, cols in blocks.items():
            d = df.assign(_y=y)[cols + ["_y", "year"]].replace([np.inf, -np.inf], np.nan).dropna()
            tr, te = d[d.year == 2013], d[d.year == 2014]
            if len(tr) < 500 or len(te) < 500:
                probe_rows.append(dict(index=name, feature_block=bname, n_train=len(tr),
                                       n_test=len(te), r2_test=np.nan))
                continue
            # drop columns that are constant in train, then standardise on train stats
            A = tr[cols].to_numpy(float)
            B = te[cols].to_numpy(float)
            sd = A.std(axis=0)
            keep_c = sd > 1e-6          # drop train-constant / near-constant columns
            A, B, mu, sd = A[:, keep_c], B[:, keep_c], A[:, keep_c].mean(axis=0), sd[keep_c]
            A = (A - mu) / sd
            B = (B - mu) / sd
            Xtr = np.column_stack([np.ones(len(tr)), A])
            Xte = np.column_stack([np.ones(len(te)), B])
            beta, *_ = np.linalg.lstsq(Xtr, tr._y.to_numpy(float), rcond=1e-10)
            Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
            # numpy 2.x raises spurious FP flags from the BLAS matmul kernel even when
            # every input and output is finite (checked: |beta| < 0.3, |Xte| < 250,
            # predictions all finite), so the flags are silenced here.
            with np.errstate(all="ignore"):
                pred = Xte @ beta
            assert np.isfinite(pred).all()
            ss_res = float(((te._y - pred) ** 2).sum())
            ss_tot = float(((te._y - tr._y.mean()) ** 2).sum())
            probe_rows.append(dict(index=name, feature_block=bname, n_train=int(len(tr)),
                                   n_test=int(len(te)), n_features=int(keep_c.sum()),
                                   r2_test=1 - ss_res / ss_tot))
    pd.DataFrame(probe_rows).to_csv(RESULTS_DIR / "label_probe_r2.csv", index=False)

    # --------------------------------------------- per-module coverage of each index
    mrows = []
    for name in INDICES:
        for m, sub in lab.groupby("code_module"):
            act = sub[sub.active_week == 1]
            mrows.append(dict(index=name, code_module=m,
                              active_student_weeks=int(len(act)),
                              share_defined=float(act[f"idx_{name}"].notna().mean()),
                              share_both_poles=float(((act[f"{name}_a"] > 0) &
                                                      (act[f"{name}_b"] > 0)).mean()),
                              mean_index=float(act[f"idx_{name}"].mean())))
    pd.DataFrame(mrows).to_csv(RESULTS_DIR / "label_coverage_by_module.csv", index=False)

    # -------------------------------- within- vs between-student variance of the index
    vrows = []
    for name in INDICES:
        d = lab.loc[lab[f"idx_{name}"].notna(), KEY + [f"idx_{name}"]]
        gm = d.groupby(KEY, observed=True)[f"idx_{name}"]
        counts = gm.size()
        ok = counts[counts >= 3].index
        d = d.set_index(KEY).loc[ok].reset_index()
        gm = d.groupby(KEY, observed=True)[f"idx_{name}"]
        means = gm.transform("mean")
        var_within = float(((d[f"idx_{name}"] - means) ** 2).mean())
        var_total = float(((d[f"idx_{name}"] - d[f"idx_{name}"].mean()) ** 2).mean())
        cls = lab.loc[d.index.intersection(lab.index)] if False else None
        vrows.append(dict(index=name, n_student_presentations=int(len(ok)),
                          n_student_weeks=int(len(d)),
                          var_total=var_total, var_within=var_within,
                          share_variance_within_student=var_within / var_total,
                          mean_student_sd=float(gm.std().mean())))
    pd.DataFrame(vrows).to_csv(RESULTS_DIR / "label_variance_decomposition.csv", index=False)

    # how often does the 3-class label change from one active week to the next?
    chrows = []
    for name in INDICES:
        cur = lab[f"cls_{name}"]
        nxt = lab.groupby(KEY, observed=True)[f"cls_{name}"].shift(-1)
        m = cur.notna() & nxt.notna()
        changed_full = pd.Series(np.nan, index=lab.index)
        changed_full[m] = (cur[m] != nxt[m]).astype(float)
        changed = changed_full[m]
        per_student = (lab.assign(_ch=changed_full)
                       .groupby(KEY, observed=True)._ch.mean().dropna())
        chrows.append(dict(index=name, n_pairs=int(m.sum()),
                           share_pairs_class_changed=float(changed.mean()),
                           share_students_with_any_change=float((per_student > 0).mean()),
                           median_student_change_rate=float(per_student.median())))
    pd.DataFrame(chrows).to_csv(RESULTS_DIR / "label_change_rates.csv", index=False)

    # ------------------------------------------------------ forecasting sample budget
    brows = []
    n_active_by_sp = lab.groupby(KEY, observed=True).active_week.sum()
    lab = lab.merge(n_active_by_sp.rename("sp_active_weeks"), on=KEY, how="left")
    for name in INDICES:
        nxt = lab.groupby(KEY, observed=True)[f"idx_{name}"].shift(-1)
        for hist in (1, 4, 8):
            ok = nxt.notna() & (lab.week >= hist) & (lab.sp_active_weeks >= 8)
            sub = lab[ok]
            brows.append(dict(index=name, min_history_weeks=hist,
                              n_forecast_instances=int(ok.sum()),
                              n_student_presentations=int(sub[KEY].drop_duplicates().shape[0]),
                              n_2013=int((sub.year == 2013).sum()),
                              n_2014=int((sub.year == 2014).sum())))
    pd.DataFrame(brows).to_csv(RESULTS_DIR / "sample_budget.csv", index=False)

    keep = KEY + ["week", "year", "clicks_total", "active_week"] + \
        [f"idx_{n}" for n in INDICES] + [f"cls_{n}" for n in INDICES]
    lab[keep].to_parquet(PROC_DIR / "weekly_labels.parquet", index=False)

    with open(RESULTS_DIR / "label_design_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)
    print(cov.to_string(index=False))
    print()
    print(pd.DataFrame(pers).to_string(index=False))
    print()
    print(pd.DataFrame(probe_rows).to_string(index=False))


if __name__ == "__main__":
    main()
