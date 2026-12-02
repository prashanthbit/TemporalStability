"""Second-platform replication, step 2: FSLSM indicator indices on EPM, count-based and
time-based, plus their reliability across the six laboratory sessions.

Mapping rationale (literature-based, same logic as the OULAD mapping; every decision is
written to results/epm_mapping.csv so a reader can disagree with a specific line):

  processing / active-reflective   Felder & Silverman (1988): active learners prefer to
      do something with the material -- try it, build it, discuss it; reflective learners
      prefer to examine and think about it first. Graf et al. (2009) operationalise this
      in an LMS as exercise/activity behaviour vs content-reading behaviour. In Deeds the
      "doing" families are the simulator and its components (Deeds, Deeds_Es, FSM_Es,
      FSM_Related, Diagram, Properties) and the write-up editor (TextEditor, TextEditor_Es);
      the "examining" families are the provided study material (Study_Es, Study_Materials).

  perception / sensing-intuitive   Felder & Silverman (1988): sensing learners are
      concrete, patient with detail and prefer established procedures; intuitive learners
      prefer concepts and dislike routine. Garcia et al. (2007) and Graf et al. (2009)
      operationalise sensing as exercise/example-bound work. In Deeds the exercise-bound
      families (Study_Es, Deeds_Es, TextEditor_Es, FSM_Es -- all tagged with a specific
      numbered exercise) are the sensing pole and the non-exercise-bound families
      (Study_Materials, Aulaweb, Deeds, TextEditor, FSM_Related) the intuitive pole.
      Diagram and Properties are excluded from this index: they are tool sub-windows that
      carry no exercise tag, so they cannot be assigned to either pole on their own label.

  understanding / sequential-global   Felder & Silverman (1988): sequential learners
      progress in linear steps, global learners jump around and revisit. EPM records the
      exercise a student is working on, so this index is built from the ORDER of exercise
      visits rather than from activity families: a run of events on an exercise the
      student had already left is a "global" (revisit) run, a run on an exercise seen for
      the first time is a "sequential" run.

  visual / verbal  NOT COMPUTABLE. EPM has no verbal channel (no forum, no chat, no
      free text); Aulaweb is a single LMS-access label. The dimension is not reported.

Two constructions per dimension, on the same poles:
  idx_count = (events_poleA - events_poleB) / (events_poleA + events_poleB)
  idx_time  = (seconds_poleA - seconds_poleB) / (seconds_poleA + seconds_poleB)
seconds = end_time - start_time (the `idle_time` field is discarded, see epm_build.py).

Run:  python epm_indices.py
Out:  ../data/processed/epm_session_indices.parquet
      results/epm_mapping.csv, results/epm_indices_summary.json,
      results/epm_reliability.csv, results/epm_count_vs_time.csv
"""
import json

import numpy as np
import pandas as pd

from config import PROC_DIR, RESULTS_DIR

EXCLUDED_FAMILIES = {"Blank": "page title not recorded by the logger",
                     "Other": "off-task activity (the data set's README gives Facebook "
                              "as the example)"}

POLES = {
    "active_reflective": dict(
        pole_a_name="active", pole_b_name="reflective",
        pole_a=["Deeds", "Deeds_Es", "FSM_Es", "FSM_Related", "Diagram", "Properties",
                "TextEditor", "TextEditor_Es"],
        pole_b=["Study_Es", "Study_Materials"]),
    "sensing_intuitive": dict(
        pole_a_name="sensing", pole_b_name="intuitive",
        pole_a=["Study_Es", "Deeds_Es", "TextEditor_Es", "FSM_Es"],
        pole_b=["Study_Materials", "Aulaweb", "Deeds", "TextEditor", "FSM_Related"]),
}
SEQ_GLOBAL = "sequential_global"   # built from exercise visit order, not from families

CONTESTED = {
    "TextEditor/TextEditor_Es -> active": (
        "writing up the solution could equally be read as reflective consolidation. This "
        "is the single most contestable line in the mapping; it is reported here rather "
        "than buried."),
    "Diagram, Properties -> active": (
        "they are simulator sub-windows, so 'doing'; but they are also where a student "
        "sits while thinking."),
}


def _runs(g):
    """Compress a student-session event sequence into runs of a constant exercise number,
    and mark each run as a first visit or a revisit."""
    x = g.ex_num.to_numpy()
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return pd.Series(np.nan, index=g.index)
    new_run = np.r_[True, x[1:] != x[:-1]] | ~ok
    run_id = np.cumsum(new_run)
    seen, revisit_run = set(), {}
    for r in np.unique(run_id):
        m = run_id == r
        v = x[m][0]
        if np.isnan(v):
            revisit_run[r] = np.nan
            continue
        revisit_run[r] = 1.0 if v in seen else 0.0
        seen.add(v)
    return pd.Series([revisit_run[r] for r in run_id], index=g.index)


def _within_lag1(d, col, nxt, m):
    """Lag-1 correlation AFTER removing each learner's own mean from both sides. The
    pooled lag-1 r mixes between-learner differences into the autocorrelation; the
    within-learner version is the one that speaks to stability over time."""
    g = d.groupby("student_id")[col].transform("mean")
    a = (d.loc[m, col] - g[m]).to_numpy()
    b = (nxt[m] - g[m]).to_numpy()
    if len(a) < 10 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ev = pd.read_parquet(PROC_DIR / "epm_events.parquet")
    ev = ev.sort_values(["student_id", "session", "start_time"]).reset_index(drop=True)
    ev["is_revisit"] = (ev.groupby(["student_id", "session"], group_keys=False)[
        ["ex_num"]].apply(_runs))
    use = ev[~ev.family.isin(EXCLUDED_FAMILIES)].copy()

    key = ["student_id", "session"]
    out = use.groupby(key).agg(n_events=("family", "size"),
                               total_s=("duration_s", "sum")).reset_index()
    for dim, spec in POLES.items():
        for pole in ["pole_a", "pole_b"]:
            m = use.family.isin(spec[pole])
            c = use[m].groupby(key).size().rename(f"{dim}_{pole}_n")
            t = use[m].groupby(key).duration_s.sum().rename(f"{dim}_{pole}_s")
            out = out.merge(c, on=key, how="left").merge(t, on=key, how="left")
        out[[f"{dim}_pole_a_n", f"{dim}_pole_b_n", f"{dim}_pole_a_s",
             f"{dim}_pole_b_s"]] = out[[f"{dim}_pole_a_n", f"{dim}_pole_b_n",
                                        f"{dim}_pole_a_s", f"{dim}_pole_b_s"]].fillna(0.0)
        for kind, sfx in [("count", "n"), ("time", "s")]:
            a, b = out[f"{dim}_pole_a_{sfx}"], out[f"{dim}_pole_b_{sfx}"]
            out[f"idx_{kind}_{dim}"] = np.where(a + b > 0, (a - b) / (a + b), np.nan)

    # sequential/global from the exercise visit order
    r = use[use.is_revisit.notna()]
    g_n = r.groupby(key).is_revisit.sum().rename(f"{SEQ_GLOBAL}_pole_a_n")
    s_n = r.groupby(key).is_revisit.apply(lambda v: float((v == 0).sum())).rename(
        f"{SEQ_GLOBAL}_pole_b_n")
    g_s = r[r.is_revisit == 1].groupby(key).duration_s.sum().rename(
        f"{SEQ_GLOBAL}_pole_a_s")
    s_s = r[r.is_revisit == 0].groupby(key).duration_s.sum().rename(
        f"{SEQ_GLOBAL}_pole_b_s")
    for col in [g_n, s_n, g_s, s_s]:
        out = out.merge(col, on=key, how="left")
    for c in out.columns:
        if c.startswith(SEQ_GLOBAL):
            out[c] = out[c].fillna(0.0)
    for kind, sfx in [("count", "n"), ("time", "s")]:
        a, b = out[f"{SEQ_GLOBAL}_pole_a_{sfx}"], out[f"{SEQ_GLOBAL}_pole_b_{sfx}"]
        out[f"idx_{kind}_{SEQ_GLOBAL}"] = np.where(a + b > 0, (a - b) / (a + b), np.nan)

    # per-family counts and seconds, used as model features later
    fam_n = use.pivot_table(index=key, columns="family", values="duration_s",
                            aggfunc="size", fill_value=0)
    fam_s = use.pivot_table(index=key, columns="family", values="duration_s",
                            aggfunc="sum", fill_value=0.0)
    fam_n.columns = [f"n_{c}" for c in fam_n.columns]
    fam_s.columns = [f"s_{c}" for c in fam_s.columns]
    extra = use.groupby(key).agg(
        n_exercises=("ex_num", "nunique"), mouse_click_left=("mouse_click_left", "sum"),
        mouse_click_right=("mouse_click_right", "sum"),
        mouse_wheel=("mouse_wheel", "sum"), mouse_movement=("mouse_movement", "sum"),
        keystroke=("keystroke", "sum"), median_event_s=("duration_s", "median"),
        p90_event_s=("duration_s", lambda v: float(v.quantile(0.9))))
    out = out.merge(fam_n.reset_index(), on=key).merge(
        fam_s.reset_index(), on=key).merge(extra.reset_index(), on=key)
    out.to_parquet(PROC_DIR / "epm_session_indices.parquet", index=False)

    # ------------------------------------------------------------------- mapping table
    rows = []
    for fam in sorted(ev.family.unique()):
        assign = []
        for dim, spec in POLES.items():
            if fam in spec["pole_a"]:
                assign.append(f"{dim}:{spec['pole_a_name']}")
            elif fam in spec["pole_b"]:
                assign.append(f"{dim}:{spec['pole_b_name']}")
        rows.append(dict(activity_family=fam, n_events=int((ev.family == fam).sum()),
                         total_seconds=float(ev.loc[ev.family == fam,
                                                    "duration_s"].sum()),
                         excluded=fam in EXCLUDED_FAMILIES,
                         exclusion_reason=EXCLUDED_FAMILIES.get(fam, ""),
                         fslsm_assignment=" ".join(assign) if assign else "(unassigned)"))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "epm_mapping.csv", index=False)

    # -------------------------------------------------------------------- reliability
    rel, dims = [], list(POLES) + [SEQ_GLOBAL]
    for kind in ["count", "time"]:
        for dim in dims:
            col = f"idx_{kind}_{dim}"
            d = out.loc[out[col].notna(), key + [col]].sort_values(key)
            g = d.groupby("student_id")[col]
            keep = g.size()[g.size() >= 3].index
            dd = d[d.student_id.isin(keep)]
            gg = dd.groupby("student_id")[col]
            within = float(((dd[col] - gg.transform("mean")) ** 2).mean())
            total = float(((dd[col] - dd[col].mean()) ** 2).mean())
            nxt = g.shift(-1)
            nxt_sess = d.groupby("student_id").session.shift(-1)
            m = d[col].notna() & nxt.notna() & (nxt_sess == d.session + 1)
            cuts = d[col].quantile([1 / 3, 2 / 3]).tolist()
            cls = pd.cut(d[col], bins=[-np.inf] + cuts + [np.inf],
                         labels=[0, 1, 2]).astype(float) if len(
                set(np.round(cuts, 10))) == 2 else pd.Series(
                np.sign(d[col]) + 1, index=d.index)
            d = d.assign(_cls=cls)
            ncls = d.groupby("student_id")._cls.shift(-1)
            mc = d._cls.notna() & ncls.notna() & (nxt_sess == d.session + 1)
            changed = (d.loc[mc, "_cls"] != ncls[mc]).astype(float)
            per_student = (d.assign(_ch=np.where(mc, (d._cls != ncls).astype(float),
                                                 np.nan))
                           .groupby("student_id")._ch.mean().dropna())
            rel.append(dict(
                dataset="EPM", construction=kind, index=dim,
                n_students=int(d.student_id.nunique()),
                n_students_ge3_sessions=int(len(keep)),
                n_student_sessions=int(len(d)),
                var_total=total, var_within_learner=within,
                share_variance_within_learner=within / total, icc=1 - within / total,
                n_consecutive_pairs=int(m.sum()),
                lag1_pearson_r=float(np.corrcoef(d.loc[m, col], nxt[m])[0, 1]),
                lag1_within_learner_r=_within_lag1(d, col, nxt, m),
                mean_abs_session_to_session_change=float(
                    (nxt[m] - d.loc[m, col]).abs().mean()),
                quantile_cut_low=cuts[0], quantile_cut_high=cuts[1],
                share_pairs_class_changed=float(changed.mean()),
                share_students_with_any_change=float((per_student > 0).mean()),
                naive_persistence_accuracy=float(1 - changed.mean()),
                naive_majority_class_share=float(
                    ncls[mc].value_counts(normalize=True).max())))
    rel = pd.DataFrame(rel)
    rel.to_csv(RESULTS_DIR / "epm_reliability.csv", index=False)

    # ------------------------------------------------ do count and time indices agree?
    cvt = []
    for dim in dims:
        d = out[[f"idx_count_{dim}", f"idx_time_{dim}"]].dropna()
        cvt.append(dict(index=dim, n=len(d),
                        pearson_r=float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]),
                        spearman_r=float(d.corr(method="spearman").iloc[0, 1]),
                        mean_count=float(d.iloc[:, 0].mean()),
                        mean_time=float(d.iloc[:, 1].mean()),
                        mean_abs_difference=float((d.iloc[:, 0] - d.iloc[:, 1]).abs()
                                                  .mean())))
    cvt = pd.DataFrame(cvt)
    cvt.to_csv(RESULTS_DIR / "epm_count_vs_time.csv", index=False)

    summary = dict(
        n_students=int(out.student_id.nunique()),
        n_student_sessions=int(len(out)),
        sessions_per_student=out.groupby("student_id").size().value_counts().to_dict(),
        excluded_families=EXCLUDED_FAMILIES,
        contested_mapping_decisions=CONTESTED,
        poles={k: {kk: vv for kk, vv in v.items()} for k, v in POLES.items()},
        sequential_global_definition=(
            "pole A (global) = events/seconds in runs on an exercise the student had "
            "already left; pole B (sequential) = runs on an exercise seen for the first "
            "time. Built from the `exercise` column's visit order."),
        visual_verbal="not computable on EPM: no verbal channel is logged")
    with open(RESULTS_DIR / "epm_indices_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(rel[["construction", "index", "n_student_sessions", "icc",
               "share_variance_within_learner", "lag1_pearson_r",
               "share_pairs_class_changed", "share_students_with_any_change",
               "naive_persistence_accuracy",
               "naive_majority_class_share"]].to_string(index=False))
    print()
    print(cvt.to_string(index=False))


if __name__ == "__main__":
    main()
