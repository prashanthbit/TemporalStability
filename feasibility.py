"""Stage 3, step 2: feasibility analysis of OULAD for weekly FSLSM indicators.

Inputs  : data/processed/*.parquet  (produced by build_weekly.py)
Outputs : code/results/*.csv, code/results/*.png, code/results/feasibility_summary.json,
          code/results/feasibility_report.md  (assembled from the CSVs, nothing typed by hand)

Run:  python code/feasibility.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (ACTIVITY_TYPES, FSLSM_MAPPING, MIN_ACTIVE_WEEKS, PROC_DIR,
                    RESULTS_DIR, SEED)

np.random.seed(SEED)
KEY = ["code_module", "code_presentation", "id_student"]
CLICK = [f"clicks_{a}" for a in ACTIVITY_TYPES]
DIMS = list(FSLSM_MAPPING)
S = {}


def save(df, name):
    df.to_csv(RESULTS_DIR / name, index=False)
    return df


def main():
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    sp = pd.read_parquet(PROC_DIR / "student_presentation.parquet")
    pre = pd.read_parquet(PROC_DIR / "precourse_activity.parquet")
    log = json.load(open(RESULTS_DIR / "build_weekly_log.json"))

    S["seed"] = SEED
    S["student_presentations"] = int(len(sp))
    S["unique_students"] = int(sp.id_student.nunique())
    S["student_weeks"] = int(len(w))
    S["clicks_in_course"] = int(w.clicks_total.sum())
    S["clicks_precourse"] = int(log["studentvle_clicks_precourse"])
    S["share_clicks_precourse"] = log["share_clicks_precourse"]
    S["share_rows_precourse"] = log["share_rows_precourse"]
    S["clicks_unmapped_by_nazempour"] = int(w.dim_unmapped.sum())

    # ---------------------------------------------------------------- (a) activity types
    tot = w.clicks_total.sum()
    rows = []
    for a in ACTIVITY_TYPES:
        c = w[f"clicks_{a}"]
        nz = c > 0
        rows.append(dict(
            activity_type=a,
            fslsm_dimension=next(d for d, t in FSLSM_MAPPING.items() if a in t),
            clicks=int(c.sum()), share_clicks=c.sum() / tot,
            student_weeks_nonzero=int(nz.sum()),
            share_student_weeks_nonzero=nz.mean(),
            n_students=int(w.loc[nz, KEY].drop_duplicates().shape[0]),
            share_students=w.loc[nz, KEY].drop_duplicates().shape[0] / len(sp),
            n_module_presentations=int(
                w.loc[nz, ["code_module", "code_presentation"]].drop_duplicates().shape[0]),
            n_modules=int(w.loc[nz, "code_module"].nunique()))
        )
    at = save(pd.DataFrame(rows).sort_values("clicks", ascending=False),
              "activity_type_overall.csv")

    bym = []
    for (m, a), in_ in [((m, a), None) for m in sorted(w.code_module.unique())
                        for a in ACTIVITY_TYPES]:
        sub = w[w.code_module == m]
        c = sub[f"clicks_{a}"]
        if c.sum() == 0 and (c > 0).sum() == 0:
            bym.append(dict(code_module=m, activity_type=a, clicks=0, share_in_module=0.0,
                            n_students=0))
            continue
        bym.append(dict(code_module=m, activity_type=a, clicks=int(c.sum()),
                        share_in_module=c.sum() / sub.clicks_total.sum(),
                        n_students=int(sub.loc[c > 0, KEY].drop_duplicates().shape[0])))
    save(pd.DataFrame(bym), "activity_type_by_module.csv")

    save(pre.groupby("activity_type").agg(
        precourse_clicks=("clicks", "sum"),
        precourse_events=("events", "sum")).reset_index().sort_values(
        "precourse_clicks", ascending=False), "precourse_by_activity_type.csv")

    # ---------------------------------------------------- (b) FSLSM dimension viability
    drows = []
    for d in DIMS:
        c = w[f"dim_{d}"]
        nz = c > 0
        drows.append(dict(
            dimension=d, n_activity_types=len(FSLSM_MAPPING[d]),
            activity_types=" ".join(FSLSM_MAPPING[d]),
            clicks=int(c.sum()), share_clicks=c.sum() / tot,
            student_weeks_nonzero=int(nz.sum()),
            share_student_weeks_nonzero=nz.mean(),
            share_of_active_student_weeks_nonzero=(
                nz & (w.clicks_total > 0)).sum() / (w.clicks_total > 0).sum(),
            n_students=int(w.loc[nz, KEY].drop_duplicates().shape[0]),
            share_students=w.loc[nz, KEY].drop_duplicates().shape[0] / len(sp),
            n_module_presentations=int(
                w.loc[nz, ["code_module", "code_presentation"]].drop_duplicates().shape[0]),
            n_modules=int(w.loc[nz, "code_module"].nunique())))
    dim = save(pd.DataFrame(drows), "fslsm_dimension_coverage.csv")

    dm = []
    for m in sorted(w.code_module.unique()):
        sub = w[w.code_module == m]
        r = dict(code_module=m, clicks_total=int(sub.clicks_total.sum()),
                 n_students=int(sub[KEY].drop_duplicates().shape[0]))
        for d in DIMS:
            r[f"share_{d}"] = sub[f"dim_{d}"].sum() / sub.clicks_total.sum()
            r[f"students_{d}"] = int(
                sub.loc[sub[f"dim_{d}"] > 0, KEY].drop_duplicates().shape[0])
        dm.append(r)
    save(pd.DataFrame(dm), "fslsm_dimension_by_module.csv")

    # understanding dimension in detail
    und = []
    for a in FSLSM_MAPPING["understanding"]:
        c = w[f"clicks_{a}"]
        nz = c > 0
        pres = w.loc[nz, ["code_module", "code_presentation"]].drop_duplicates()
        und.append(dict(activity_type=a, clicks=int(c.sum()),
                        student_weeks_nonzero=int(nz.sum()),
                        n_students=int(w.loc[nz, KEY].drop_duplicates().shape[0]),
                        module_presentations=" ".join(
                            pres.code_module + "-" + pres.code_presentation)))
    save(pd.DataFrame(und), "understanding_detail.csv")

    # how many dimensions are simultaneously non-zero in an active student-week
    act = w[w.clicks_total > 0]
    ndim = (act[[f"dim_{d}" for d in DIMS]] > 0).sum(axis=1)
    save(ndim.value_counts().sort_index().rename_axis("n_dimensions_nonzero")
         .reset_index(name="active_student_weeks"), "dimensions_nonzero_per_week.csv")
    S["active_student_weeks"] = int(len(act))
    S["share_active_weeks_with_ge2_dims"] = float((ndim >= 2).mean())

    # ------------------------------------------------------------------- (c) sparsity
    S["share_student_weeks_zero_clicks"] = float((w.clicks_total == 0).mean())
    S["share_student_weeks_zero_clicks_before_unreg"] = float(
        (w.loc[w.after_unregistration == 0, "clicks_total"] == 0).mean())
    S["share_student_presentations_never_active"] = float((sp.n_active_weeks == 0).mean())

    hist = (sp.n_active_weeks.value_counts().sort_index()
            .rename_axis("n_active_weeks").reset_index(name="n_student_presentations"))
    hist["share"] = hist.n_student_presentations / len(sp)
    hist["cum_share"] = hist.share.cumsum()
    save(hist, "sparsity_active_weeks_hist.csv")

    q = sp.n_active_weeks.describe(percentiles=[.1, .25, .5, .75, .9]).to_dict()
    S["active_weeks_per_student"] = {k: float(v) for k, v in q.items()}
    for k in (1, 4, 8, 12, 16, 20):
        S[f"student_presentations_with_ge{k}_active_weeks"] = int((sp.n_active_weeks >= k).sum())
        S[f"share_with_ge{k}_active_weeks"] = float((sp.n_active_weeks >= k).mean())
    S["min_active_weeks_threshold"] = MIN_ACTIVE_WEEKS

    bp = (sp.groupby(["code_module", "code_presentation"])
          .agg(n_students=("id_student", "size"),
               n_students_ge_thresh=("n_active_weeks", lambda s: int((s >= MIN_ACTIVE_WEEKS).sum())),
               median_active_weeks=("n_active_weeks", "median"),
               mean_active_weeks=("n_active_weeks", "mean"),
               weeks_in_presentation=("n_weeks_grid", "max"),
               median_clicks=("clicks_total", "median")).reset_index())
    bp["share_ge_thresh"] = bp.n_students_ge_thresh / bp.n_students
    save(bp, "sparsity_by_presentation.csv")

    # weekly activity profile across the course
    wk = (w.groupby("week").agg(share_active=("active_week", "mean"),
                                mean_clicks=("clicks_total", "mean"),
                                student_weeks=("active_week", "size")).reset_index())
    save(wk, "weekly_activity_profile.csv")

    # -------------------------------------------------------------- (d) temporal split
    yr = (sp.groupby(["presentation_year", "code_presentation"])
          .agg(n_student_presentations=("id_student", "size"),
               n_modules=("code_module", "nunique"),
               n_ge_thresh=("n_active_weeks", lambda s: int((s >= MIN_ACTIVE_WEEKS).sum())),
               clicks=("clicks_total", "sum")).reset_index())
    save(yr, "presentation_year_split.csv")

    mod_year = pd.crosstab(sp.code_module, sp.presentation_year)
    save(mod_year.reset_index(), "module_by_year_counts.csv")
    S["students_2013"] = int((sp.presentation_year == 2013).sum())
    S["students_2014"] = int((sp.presentation_year == 2014).sum())
    S["students_2013_ge_thresh"] = int(
        ((sp.presentation_year == 2013) & (sp.n_active_weeks >= MIN_ACTIVE_WEEKS)).sum())
    S["students_2014_ge_thresh"] = int(
        ((sp.presentation_year == 2014) & (sp.n_active_weeks >= MIN_ACTIVE_WEEKS)).sum())
    S["modules_in_2013"] = sorted(mod_year.index[mod_year[2013] > 0].tolist())
    S["modules_in_both_years"] = sorted(
        mod_year.index[(mod_year[2013] > 0) & (mod_year[2014] > 0)].tolist())
    S["students_overlapping_both_years"] = int(
        sp.groupby("id_student").presentation_year.nunique().gt(1).sum())

    # --------------------------------------------------- persistence / label triviality
    # week-to-week persistence of the dimension profile among active weeks.
    a2 = w[["code_module", "code_presentation", "id_student", "week"] +
           [f"dim_{d}" for d in DIMS] + ["clicks_total"]].copy()
    for d in DIMS:
        a2[f"share_{d}"] = np.where(a2.clicks_total > 0,
                                    a2[f"dim_{d}"] / a2.clicks_total.replace(0, np.nan), np.nan)
    share_cols = [f"share_{d}" for d in DIMS]
    a2["argmax_dim"] = (a2.loc[a2.clicks_total > 0, share_cols].idxmax(axis=1)
                        .reindex(a2.index))
    a2 = a2.sort_values(KEY + ["week"])
    g = a2.groupby(KEY, observed=True)
    prows = []
    for d in DIMS:
        cur, nxt = a2[f"share_{d}"], g[f"share_{d}"].shift(-1)
        m = cur.notna() & nxt.notna()
        prows.append(dict(dimension=d, n_pairs=int(m.sum()),
                          lag1_pearson_r=float(np.corrcoef(cur[m], nxt[m])[0, 1]),
                          mean_abs_change=float((nxt[m] - cur[m]).abs().mean())))
    save(pd.DataFrame(prows), "weekly_persistence.csv")
    nxt_arg = g["argmax_dim"].shift(-1)
    m = a2.argmax_dim.notna() & nxt_arg.notna()
    S["argmax_dim_pairs"] = int(m.sum())
    S["argmax_dim_persistence_rate"] = float((a2.argmax_dim[m] == nxt_arg[m]).mean())
    S["argmax_dim_majority_rate"] = float(
        a2.argmax_dim[m].value_counts(normalize=True).max())

    # -------------------------------------------------------------- assessment features
    asr = dict(
        share_student_weeks_with_submission=float(w.submitted_this_week.mean()),
        share_active_student_weeks_with_submission=float(
            w.loc[w.clicks_total > 0, "submitted_this_week"].mean()),
        share_students_with_any_submission=float((sp.n_submitted > 0).mean()),
        mean_days_early=float(w.loc[w.n_submitted > 0, "mean_days_early"].mean()),
        median_days_early=float(w.loc[w.n_submitted > 0, "mean_days_early"].median()),
        share_submissions_late=float(
            w.n_late.sum() / max(w.n_submitted.sum(), 1)),
        submissions_before_day0=int(json.load(
            open(RESULTS_DIR / "build_weekly_log.json"))["submissions_before_day0"]),
        banked_submissions=int(log["submissions_banked"]))
    save(pd.DataFrame([asr]), "assessment_coverage.csv")
    S["assessment"] = asr

    # ------------------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = at.sort_values("clicks", ascending=True)
    ax.barh(t.activity_type, t.share_clicks * 100)
    ax.set_xlabel("share of in-course clicks (%)"); ax.set_xscale("symlog", linthresh=0.01)
    ax.set_title("OULAD clicks by activity type (log scale)")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fig_activity_share.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(hist.n_active_weeks, hist.n_student_presentations)
    ax.axvline(MIN_ACTIVE_WEEKS - 0.5, color="r", ls="--",
               label=f">= {MIN_ACTIVE_WEEKS} active weeks")
    ax.set_xlabel("active weeks per student-presentation")
    ax.set_ylabel("student-presentations"); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fig_active_weeks_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(wk.week, wk.share_active * 100, marker="o", ms=3)
    ax.set_xlabel("course week"); ax.set_ylabel("% of enrolled students active")
    ax.set_title("Weekly activity across the presentation")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fig_weekly_activity.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "feasibility_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)

    # ---------------------------------------------------------------- generated report
    lines = ["# OULAD feasibility report (auto-generated by code/feasibility.py)", "",
             f"Seed {SEED}. All numbers come from data/processed/*.parquet.", "",
             "## Scale", ""]
    lines += [f"- student-presentations: {S['student_presentations']:,} "
              f"({S['unique_students']:,} distinct students)",
              f"- student-weeks in the dense grid: {S['student_weeks']:,}",
              f"- in-course clicks (date >= 0): {S['clicks_in_course']:,}",
              f"- pre-course clicks (date < 0): {S['clicks_precourse']:,} "
              f"({S['share_clicks_precourse']*100:.2f}% of all clicks)",
              "", "## Activity types", "", at.to_markdown(index=False, floatfmt=".4f"),
              "", "## FSLSM dimensions (Nazempour 2023 mapping)", "",
              dim.drop(columns="activity_types").to_markdown(index=False, floatfmt=".4f"),
              "", "## Sparsity", "",
              f"- share of student-weeks with zero clicks: "
              f"{S['share_student_weeks_zero_clicks']*100:.1f}%",
              f"- student-presentations with >= {MIN_ACTIVE_WEEKS} active weeks: "
              f"{S[f'student_presentations_with_ge{MIN_ACTIVE_WEEKS}_active_weeks']:,} "
              f"({S[f'share_with_ge{MIN_ACTIVE_WEEKS}_active_weeks']*100:.1f}%)",
              "", "## Temporal hold-out", "",
              yr.to_markdown(index=False), ""]
    (RESULTS_DIR / "feasibility_report.md").write_text("\n".join(lines))
    print(json.dumps(S, indent=2, default=str))


if __name__ == "__main__":
    main()
