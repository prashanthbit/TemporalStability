"""Stage 4: shared dataset for every method (one protocol, identical splits/features/labels).

Builder:  python dataset.py     -> data/processed/model_*.{npz,parquet}
Loader:   from dataset import load_task; task = load_task("active_reflective", mode="full")

Protocol (settled 2026-09-28, see STATUS.md):
  * cohort  : the 6 modules present in both 2013 and 2014 (AAA BBB DDD EEE FFF GGG);
              student-presentations with >= 8 active weeks.
  * split   : train = 2013 presentations, test = 2014 presentations, grouped by
              id_student -- students appearing in both years keep their 2013 rows only.
              A validation set is carved out of train by student (20%, seed 20260928).
  * label   : 3-class discretisation of the bipolar index at week t+1 at the 1/3 and 2/3
              EMPIRICAL QUANTILES of the training rows (not tertiles of the class counts:
              for a degenerate index a cut can coincide with a pole, so the classes are
              unbalanced - see results/instance_counts.csv).
  * scope   : sensing_intuitive is restricted to DDD/FFF/GGG (both poles >= 10% of the
              training labels) for training and evaluation alike.
  * inputs  : weeks <= t only. Nothing from week t+1 enters the features.
  * modes   : "full"   = every week-<=t feature;
              "family" = ablation, the activity types that constitute the target index and
                         the target's own lagged index are removed from the inputs.
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import ACTIVITY_TYPES, PROC_DIR, RESULTS_DIR, SEED
from label_design import INDICES

KEY = ["code_module", "code_presentation", "id_student"]
MODULES = ["AAA", "BBB", "DDD", "EEE", "FFF", "GGG"]   # present in both 2013 and 2014
MIN_ACTIVE_WEEKS = 8
MIN_T = 3           # at least 4 weeks of history (weeks 0..3) before the first forecast
WINDOW = 8          # sequence length fed to the temporal models
N_CLASSES = 3
# `sensing_intuitive` is CANONICALLY restricted to the three modules in which both poles
# exceed 10% of the training labels (DDD, FFF, GGG). Module AAA has no quiz material at
# all, so every instance there is class 0 and every method - majority included - scores
# macro-F1 = 1.000 on it. The restriction applies to training AND evaluation, and the
# quantile cut points are fitted on the restricted training rows.
# `sensing_intuitive_modnorm` (per-module cuts over all modules) was a stage-3 diagnostic
# and is NOT part of the reported results any more: it tested whether module
# normalisation repairs the one-sidedness (it does not - AAA stays at 100% class 0).
TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]
TARGET_MODULES = {"sensing_intuitive": ["DDD", "FFF", "GGG"]}
BASE_INDEX = {t: t.replace("_modnorm", "") for t in TARGETS}

WEEK_FEATURES = (
    [f"clicks_{a}" for a in ACTIVITY_TYPES] +
    ["clicks_total", "n_active_days", "n_sites", "n_new_sites", "n_repeat_sites",
     "n_types_used", "repeat_site_ratio", "clicks_per_site", "active_week"] +
    ["n_sub_TMA", "n_sub_CMA", "n_sub_Exam", "days_early_TMA", "days_early_CMA",
     "n_due_TMA", "n_due_CMA", "n_due_Exam", "submitted_this_week"] +
    [f"idx_{i}" for i in INDICES] + [f"has_{i}" for i in INDICES] + ["week_norm"])

LOG_COLS = [f"clicks_{a}" for a in ACTIVITY_TYPES] + [
    "clicks_total", "n_sites", "n_new_sites", "n_repeat_sites", "clicks_per_site"]


# --------------------------------------------------------------------------- builder
def _weekly_feature_frame():
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    w = w.merge(lab[KEY + ["week"] + [f"idx_{i}" for i in INDICES]], on=KEY + ["week"],
                how="left")
    w = w[w.code_module.isin(MODULES)].copy()
    for i in INDICES:
        w[f"has_{i}"] = w[f"idx_{i}"].notna().astype("float32")
        w[f"idx_{i}"] = w[f"idx_{i}"].fillna(0.0)
    for c in ["repeat_site_ratio", "clicks_per_site", "days_early_TMA", "days_early_CMA"]:
        w[c] = w[c].fillna(0.0)
    for c in LOG_COLS:
        w[c] = np.log1p(w[c])
    w["days_early_TMA"] = w.days_early_TMA / 30.0
    w["days_early_CMA"] = w.days_early_CMA / 30.0
    w["week_norm"] = w.week / 38.0
    return w


def main(cohort="retrospective", prefix_weeks=8, prefix_min_active=4, suffix=""):
    """cohort="retrospective": >= 8 active weeks over the whole presentation (the protocol
    used for every headline result; it uses information unavailable at prediction time).
    cohort="prefix": >= `prefix_min_active` active weeks among weeks 0..`prefix_weeks`-1,
    which a real deployment could evaluate. Used for the sensitivity analysis."""
    rng = np.random.default_rng(SEED)
    w = _weekly_feature_frame()
    sp = pd.read_parquet(PROC_DIR / "student_presentation.parquet")
    sp = sp[sp.code_module.isin(MODULES)].copy()
    if cohort == "retrospective":
        sp = sp[sp.n_active_weeks >= MIN_ACTIVE_WEEKS].copy()
    elif cohort == "prefix":
        wk = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
        pre = (wk[wk.week < prefix_weeks].groupby(KEY, observed=True).active_week.sum()
               .rename("prefix_active_weeks").reset_index())
        sp = sp.merge(pre, on=KEY, how="left")
        sp = sp[sp.prefix_active_weeks.fillna(0) >= prefix_min_active].copy()
    else:
        raise ValueError(cohort)

    # students appearing in both years -> keep their 2013 rows only
    yrs = sp.groupby("id_student").presentation_year.nunique()
    both = set(yrs[yrs > 1].index)
    drop = sp.id_student.isin(both) & (sp.presentation_year == 2014)
    log = {"seed": SEED, "modules": MODULES, "cohort_rule": cohort,
           "prefix_weeks": prefix_weeks, "prefix_min_active": prefix_min_active,
           "student_presentations_after_cohort_filter": int(len(sp)),
           "students_in_both_years": int(len(both)),
           "student_presentations_dropped_cross_year_2014": int(drop.sum())}
    sp = sp[~drop].reset_index(drop=True)
    sp["sp_index"] = np.arange(len(sp))

    w = w.merge(sp[KEY + ["sp_index"]], on=KEY, how="inner")
    n_weeks = int(w.week.max()) + 1
    W = np.zeros((len(sp), n_weeks, len(WEEK_FEATURES)), dtype=np.float32)
    W[w.sp_index.to_numpy(), w.week.to_numpy()] = w[WEEK_FEATURES].to_numpy(np.float32)

    # ---- instances: (student-presentation, t) with a defined label at t+1
    inst = w[["sp_index", "week"] + [f"idx_{i}" for i in INDICES] +
             [f"has_{i}" for i in INDICES]].sort_values(["sp_index", "week"])
    nxt = inst.groupby("sp_index")
    rows = pd.DataFrame({"sp_index": inst.sp_index.to_numpy(), "t": inst.week.to_numpy()})
    for i in INDICES:
        rows[f"y_{i}"] = np.where(nxt[f"has_{i}"].shift(-1).to_numpy() == 1,
                                  nxt[f"idx_{i}"].shift(-1).to_numpy(), np.nan)
    rows["same_sp_next"] = nxt.sp_index.shift(-1).to_numpy() == rows.sp_index
    rows = rows[(rows.t >= MIN_T) & rows.same_sp_next].drop(columns="same_sp_next")
    rows = rows.merge(sp[["sp_index", "code_module", "code_presentation", "id_student",
                          "presentation_year", "final_result"]], on="sp_index")

    # ---- split
    tr_mask = rows.presentation_year == 2013
    students = rows.loc[tr_mask, "id_student"].unique()
    val_students = set(rng.choice(students, size=int(0.2 * len(students)), replace=False))
    rows["split"] = np.where(~tr_mask, "test",
                             np.where(rows.id_student.isin(val_students), "val", "train"))

    # ---- labels: empirical quantile cuts from TRAIN rows only
    cuts = {}
    for tgt in TARGETS:
        idx = BASE_INDEX[tgt]
        y = rows[f"y_{idx}"].copy()
        in_scope = (rows.code_module.isin(TARGET_MODULES[tgt])
                    if tgt in TARGET_MODULES else pd.Series(True, index=rows.index))
        y[~in_scope] = np.nan
        cls = pd.Series(np.nan, index=rows.index)
        if tgt.endswith("_modnorm"):
            for m, sub in rows.groupby("code_module"):
                tr = sub[(sub.split == "train")][f"y_{idx}"].dropna()
                c = list(tr.quantile([1 / 3, 2 / 3]))
                cuts[f"{tgt}|{m}"] = c
                cls.loc[sub.index] = _cut(y.loc[sub.index], c)
        else:
            tr = y[rows.split == "train"].dropna()
            c = list(tr.quantile([1 / 3, 2 / 3]))
            cuts[tgt] = c
            cls[:] = _cut(y, c)
        rows[f"cls_{tgt}"] = cls
        rows[f"idx_{tgt}"] = y
    # NOT tertiles: for a degenerate index the 1/3 and 2/3 quantiles can coincide with a
    # pole, so these are empirical quantile cut points and the classes are not balanced.
    log["empirical_quantile_cuts_train_only"] = cuts
    log["target_modules"] = TARGET_MODULES

    # ---- persistence reference: the same label rule applied to week t
    cur = w[["sp_index", "week"] + [f"idx_{i}" for i in INDICES] +
            [f"has_{i}" for i in INDICES]].rename(
        columns={"week": "t", **{f"idx_{i}": f"cur_idx_{i}" for i in INDICES},
                 **{f"has_{i}": f"cur_has_{i}" for i in INDICES}})
    assert not set(cur.columns) & set(rows.columns) - {"sp_index", "t"}
    rows = rows.merge(cur, on=["sp_index", "t"], how="left", validate="many_to_one")
    for tgt in TARGETS:
        idx = BASE_INDEX[tgt]
        in_scope = (rows.code_module.isin(TARGET_MODULES[tgt]).to_numpy()
                    if tgt in TARGET_MODULES else np.ones(len(rows), bool))
        cur_idx = np.where((rows[f"cur_has_{idx}"] == 1) & in_scope,
                           rows[f"cur_idx_{idx}"], np.nan)
        if tgt.endswith("_modnorm"):
            p = pd.Series(np.nan, index=rows.index)
            for m, sub in rows.groupby("code_module"):
                p.loc[sub.index] = _cut(pd.Series(cur_idx, index=rows.index).loc[sub.index],
                                        cuts[f"{tgt}|{m}"])
        else:
            p = _cut(pd.Series(cur_idx, index=rows.index), cuts[tgt])
        rows[f"persist_{tgt}"] = p

    # ---- static covariates per student-presentation
    stat, stat_names = _static_matrix(sp)

    np.savez_compressed(PROC_DIR / f"model_weekly_features{suffix}.npz", W=W,
                        week_features=np.array(WEEK_FEATURES), static=stat,
                        static_names=np.array(stat_names))
    rows.to_parquet(PROC_DIR / f"model_instances{suffix}.parquet", index=False)
    sp.to_parquet(PROC_DIR / f"model_student_presentations{suffix}.parquet", index=False)

    log["instances"] = int(len(rows))
    log["instances_per_split"] = rows.split.value_counts().to_dict()
    for tgt in TARGETS:
        log[f"labelled_{tgt}"] = {k: int(v) for k, v in
                                  rows.groupby("split")[f"cls_{tgt}"].count().items()}
    log["weekly_tensor_shape"] = list(W.shape)
    log["n_static_features"] = len(stat_names)
    with open(RESULTS_DIR / f"dataset_log{suffix}.json", "w") as f:
        json.dump(log, f, indent=2, default=str)
    print(json.dumps(log, indent=2, default=str))


def _cut(s, c):
    if len(set(np.round(c, 10))) < 2:      # degenerate index -> sign-based classes
        return pd.Series(np.where(s.isna(), np.nan,
                                  np.where(s < 0, 0.0, np.where(s == 0, 1.0, 2.0))),
                         index=s.index)
    return pd.cut(s, bins=[-np.inf, c[0], c[1], np.inf], labels=[0, 1, 2]).astype(float)


def _static_matrix(sp):
    cats = ["gender", "age_band", "highest_education", "imd_band", "disability",
            "region", "code_module", "presentation_term"]
    num = sp[["num_of_prev_attempts", "studied_credits", "precourse_clicks",
              "date_registration", "n_weeks_grid"]].copy()
    num["studied_credits"] = num.studied_credits / 100.0
    num["precourse_clicks"] = np.log1p(num.precourse_clicks)
    num["date_registration"] = num.date_registration.fillna(0).clip(-365, 0) / 100.0
    num["n_weeks_grid"] = num.n_weeks_grid / 39.0
    d = pd.get_dummies(sp[cats].astype(str), dummy_na=False)
    X = np.hstack([num.to_numpy(np.float32), d.to_numpy(np.float32)])
    return X.astype(np.float32), list(num.columns) + list(d.columns)


# ---------------------------------------------------------------------------- loader
# Aggregate weekly features that MIX activity families (clicks_total sums every type,
# so it still carries the label family). They are kept in mode="family" and removed in
# mode="family_strict".
MIXED_AGGREGATES = ["clicks_total", "n_sites", "n_new_sites", "n_repeat_sites",
                    "n_types_used", "repeat_site_ratio", "clicks_per_site", "active_week",
                    "n_active_days"]


def _excluded_columns(target, mode, exclude_types=None):
    """Columns removed from the inputs in the family-separation ablations.

    mode="family"        drop the activity types that constitute the target index and the
                         target's own lagged index. Aggregate volume features remain, so
                         the label family still leaks in through the totals.
    mode="family_strict" additionally drop every aggregate that mixes activity families.
    """
    if mode == "full":
        return set()
    if exclude_types is not None:          # alternative label definitions
        out = {f"clicks_{t}" for t in exclude_types}
        if mode == "family_strict":
            out |= set(MIXED_AGGREGATES)
            out |= {f"idx_{i}" for i in INDICES} | {f"has_{i}" for i in INDICES}
        return out
    idx = BASE_INDEX[target]
    types = set(INDICES[idx]["pole_a"]) | set(INDICES[idx]["pole_b"])
    out = {f"clicks_{t}" for t in types} | {f"idx_{idx}", f"has_{idx}"}
    if mode == "family_strict":
        out |= set(MIXED_AGGREGATES)
        # every other index shares at least one activity type with the target (all four
        # indices use oucontent, for instance), so the lagged indices of the OTHER
        # dimensions leak the target's poles too and must go as well.
        out |= {f"idx_{i}" for i in INDICES} | {f"has_{i}" for i in INDICES}
    return out


def load_task(target, mode="full", window=WINDOW, labels=None, exclude_types=None,
              suffix=""):
    """Return a dict with sequence tensors, tabular matrices, labels and split masks.

    labels        optional DataFrame [sp_index, t, cls, persist] replacing the built-in
                  label columns; used by the mapping-robustness and permutation analyses.
    exclude_types activity types that constitute an alternative label, for the family
                  ablations of those alternative labels.
    suffix        read an alternative dataset build, e.g. "_prefix".
    """
    z = np.load(PROC_DIR / f"model_weekly_features{suffix}.npz", allow_pickle=True)
    W, names = z["W"], list(z["week_features"])
    static, static_names = z["static"], list(z["static_names"])
    rows = pd.read_parquet(PROC_DIR / f"model_instances{suffix}.parquet")
    if labels is not None:
        rows = rows.drop(columns=[c for c in rows.columns
                                  if c.startswith(("cls_", "persist_"))])
        rows = rows.merge(labels.rename(columns={"cls": f"cls_{target}",
                                                 "persist": f"persist_{target}"}),
                          on=["sp_index", "t"], how="left")

    keep_cols = [i for i, n in enumerate(names)
                 if n not in _excluded_columns(target, mode, exclude_types)]
    kept_names = [names[i] for i in keep_cols]

    m = rows[f"cls_{target}"].notna().to_numpy()
    rows = rows[m].reset_index(drop=True)
    sp_idx = rows.sp_index.to_numpy()
    t = rows.t.to_numpy()

    wk = t[:, None] - np.arange(window - 1, -1, -1)[None, :]      # t-window+1 .. t
    valid = wk >= 0
    wk = np.clip(wk, 0, None)
    Xs = W[sp_idx[:, None], wk][:, :, keep_cols]
    Xs = Xs * valid[:, :, None]
    Xstat = static[sp_idx]

    # tabular view: last week, window mean, window slope, cumulative mean over weeks <= t
    last = Xs[:, -1, :]
    mean_w = Xs.sum(axis=1) / np.maximum(valid.sum(axis=1)[:, None], 1)
    delta = Xs[:, -1, :] - Xs[:, -2, :]
    cum = np.zeros_like(last)
    csum = np.cumsum(W[:, :, keep_cols], axis=1)
    cum = csum[sp_idx, t] / (t + 1)[:, None]
    Xt = np.hstack([last, mean_w, delta, cum, Xstat,
                    (t / 38.0)[:, None]]).astype(np.float32)
    tab_names = ([f"last__{n}" for n in kept_names] + [f"mean8__{n}" for n in kept_names] +
                 [f"delta__{n}" for n in kept_names] + [f"cummean__{n}" for n in kept_names] +
                 [f"stat__{n}" for n in static_names] + ["t_norm"])

    y = rows[f"cls_{target}"].to_numpy().astype(int)
    persist = rows[f"persist_{target}"].to_numpy()
    split = rows.split.to_numpy()
    return dict(Xs=Xs.astype(np.float32), Xstat=Xstat.astype(np.float32),
                Xt=Xt, y=y, persist=persist, split=split, rows=rows,
                seq_names=kept_names, tab_names=tab_names, target=target, mode=mode)


def standardise(task):
    """Z-score continuous features WITHIN module, using train statistics only."""
    tr = task["split"] == "train"
    mods = task["rows"].code_module.to_numpy()
    Xt = task["Xt"].copy()
    Xs = task["Xs"].copy()
    for m in np.unique(mods):
        sel, selr = (mods == m), (mods == m) & tr
        if selr.sum() < 50:
            selr = tr
        mu, sd = Xt[selr].mean(0), Xt[selr].std(0)
        sd[sd < 1e-6] = 1.0
        Xt[sel] = (Xt[sel] - mu) / sd
        mus = Xs[selr].reshape(-1, Xs.shape[2]).mean(0)
        sds = Xs[selr].reshape(-1, Xs.shape[2]).std(0)
        sds[sds < 1e-6] = 1.0
        Xs[sel] = (Xs[sel] - mus) / sds
    task["Xt"], task["Xs"] = np.nan_to_num(Xt), np.nan_to_num(Xs)
    return task


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["retrospective", "prefix"],
                    default="retrospective")
    ap.add_argument("--prefix-weeks", type=int, default=8)
    ap.add_argument("--prefix-min-active", type=int, default=4)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    main(cohort=a.cohort, prefix_weeks=a.prefix_weeks,
         prefix_min_active=a.prefix_min_active, suffix=a.suffix)
