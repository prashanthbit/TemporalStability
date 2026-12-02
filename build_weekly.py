"""Stage 3, step 1: build the per-student, per-module-presentation, per-WEEK tables.

Inputs  : data/raw/*.csv (OULAD, Kuzilek et al. 2017, CC BY 4.0)
Outputs : data/processed/weekly_activity.parquet
          data/processed/student_presentation.parquet
          data/processed/precourse_activity.parquet
          data/processed/assessment_calendar.parquet
          code/results/build_weekly_log.json

studentVle.csv (10.65M rows, 433 MB) is streamed with pyarrow in record batches and
aggregated incrementally, so peak memory stays around 1-2 GB.

Run:  python code/build_weekly.py
"""
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

from config import (ACTIVITY_TYPES, DAYS_PER_WEEK, FSLSM_MAPPING, PROC_DIR,
                    RAW_DIR, RESULTS_DIR, SEED)

np.random.seed(SEED)

KEY = ["code_module", "code_presentation", "id_student"]
LOG = {"seed": SEED, "days_per_week": DAYS_PER_WEEK}


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- vle map
def load_vle():
    vle = pd.read_csv(RAW_DIR / "vle.csv")
    # Join key is the triple (id_site, code_module, code_presentation) as specified,
    # even though id_site happens to be globally unique in OULAD (checked below).
    assert vle.duplicated(["id_site", "code_module", "code_presentation"]).sum() == 0
    LOG["vle_rows"] = int(len(vle))
    LOG["vle_id_site_globally_unique"] = bool(vle.id_site.nunique() == len(vle))
    return vle


# ----------------------------------------------------------------- studentVle stream
def stream_student_vle(vle):
    """Stream studentVle, join activity_type, accumulate partial aggregates."""
    site2type = dict(zip(vle.id_site, vle.activity_type))
    site_triple = set(zip(vle.id_site, vle.code_module, vle.code_presentation))

    parts_act, parts_day, parts_site, parts_pre = [], [], [], []
    n_rows = n_clicks = 0
    n_pre_rows = n_pre_clicks = 0
    n_unmatched_site = n_triple_mismatch = 0

    read_opts = pv.ReadOptions(block_size=64 << 20)
    conv_opts = pv.ConvertOptions(column_types={
        "code_module": pa.string(), "code_presentation": pa.string(),
        "id_student": pa.int32(), "id_site": pa.int32(),
        "date": pa.int16(), "sum_click": pa.int32()})
    reader = pv.open_csv(RAW_DIR / "studentVle.csv", read_options=read_opts,
                         convert_options=conv_opts)

    for i, batch in enumerate(reader):
        df = batch.to_pandas()
        n_rows += len(df)
        n_clicks += int(df.sum_click.sum())

        df["activity_type"] = df.id_site.map(site2type)
        n_unmatched_site += int(df.activity_type.isna().sum())
        # consistency check of the full triple key on a sample of each batch
        smp = df.head(20000)
        n_triple_mismatch += int(sum(
            (s, m, p) not in site_triple for s, m, p
            in zip(smp.id_site, smp.code_module, smp.code_presentation)))
        df = df.dropna(subset=["activity_type"])

        pre = df[df.date < 0]
        if len(pre):
            n_pre_rows += len(pre)
            n_pre_clicks += int(pre.sum_click.sum())
            parts_pre.append(pre.groupby(KEY + ["activity_type"], observed=True)
                             .agg(clicks=("sum_click", "sum"),
                                  events=("sum_click", "size")).reset_index())

        cur = df[df.date >= 0].copy()
        if not len(cur):
            continue
        cur["week"] = (cur.date // DAYS_PER_WEEK).astype("int16")

        parts_act.append(cur.groupby(KEY + ["week", "activity_type"], observed=True)
                         .agg(clicks=("sum_click", "sum"),
                              events=("sum_click", "size")).reset_index())
        parts_day.append(cur[KEY + ["week", "date"]].drop_duplicates())
        parts_site.append(cur[KEY + ["week", "id_site"]].drop_duplicates())
        if i % 10 == 0:
            _log(f"  studentVle batch {i}, {n_rows:,} rows so far")

    LOG.update(dict(
        studentvle_rows=n_rows, studentvle_clicks=n_clicks,
        studentvle_rows_precourse=n_pre_rows, studentvle_clicks_precourse=n_pre_clicks,
        share_rows_precourse=n_pre_rows / n_rows,
        share_clicks_precourse=n_pre_clicks / n_clicks,
        rows_with_unmatched_id_site=n_unmatched_site,
        triple_key_mismatches_in_sample=n_triple_mismatch))

    def _regroup(parts, keys, how):
        df = pd.concat(parts, ignore_index=True)
        return df.groupby(keys, observed=True).agg(how).reset_index() if how \
            else df.drop_duplicates(keys)

    act = _regroup(parts_act, KEY + ["week", "activity_type"],
                   {"clicks": "sum", "events": "sum"})
    days = _regroup(parts_day, KEY + ["week", "date"], None)
    sites = _regroup(parts_site, KEY + ["week", "id_site"], None)
    pre = _regroup(parts_pre, KEY + ["activity_type"],
                   {"clicks": "sum", "events": "sum"})
    return act, days, sites, pre


# ------------------------------------------------------------------------ assessments
def build_assessments(courses):
    assess = pd.read_csv(RAW_DIR / "assessments.csv")
    assess["due_date_imputed"] = assess.date.isna()
    # 11 exams have no date; OULAD convention: the exam sits at the end of the
    # presentation, so impute the module presentation length.
    assess = assess.merge(courses, on=["code_module", "code_presentation"], how="left")
    assess["date"] = assess.date.fillna(assess.module_presentation_length)
    assess = assess.rename(columns={"date": "due_date"})
    assess["due_week"] = np.floor(assess.due_date / DAYS_PER_WEEK).astype(int)

    sa = pd.read_csv(RAW_DIR / "studentAssessment.csv")
    LOG["student_assessment_rows"] = int(len(sa))
    sa = sa.merge(assess[["id_assessment", "code_module", "code_presentation",
                          "assessment_type", "due_date", "due_week", "weight",
                          "due_date_imputed"]], on="id_assessment", how="left")
    LOG["student_assessment_unmatched"] = int(sa.code_module.isna().sum())
    sa = sa.dropna(subset=["code_module"])

    sa["sub_week"] = np.floor(sa.date_submitted / DAYS_PER_WEEK).astype(int)
    sa["days_early"] = sa.due_date - sa.date_submitted      # >0 early, <0 late
    sa["is_late"] = (sa.days_early < 0).astype(int)
    sa["is_banked"] = sa.is_banked.astype(int)

    LOG["submissions_before_day0"] = int((sa.date_submitted < 0).sum())
    LOG["submissions_banked"] = int(sa.is_banked.sum())

    timing = sa[sa.is_banked == 0]
    wk = (timing.groupby(KEY + ["sub_week"], observed=True)
          .agg(n_submitted=("id_assessment", "size"),
               mean_days_early=("days_early", "mean"),
               min_days_early=("days_early", "min"),
               n_late=("is_late", "sum"),
               mean_score=("score", "mean"),
               sum_weight=("weight", "sum")).reset_index()
          .rename(columns={"sub_week": "week"}))
    banked = (sa[sa.is_banked == 1].groupby(KEY + ["sub_week"], observed=True)
              .size().reset_index(name="n_banked").rename(columns={"sub_week": "week"}))
    wk = wk.merge(banked, on=KEY + ["week"], how="outer")

    # Per assessment type. CMA due dates behave like nominal dates (47.2% of CMA
    # submissions land after them vs 16.8% of TMAs), so timing features are kept
    # separate per type and clipped to [-30, 60] days instead of being pooled.
    for atype in ["TMA", "CMA", "Exam"]:
        t = timing[timing.assessment_type == atype].copy()
        t["days_early_clip"] = t.days_early.clip(-30, 60)
        part = (t.groupby(KEY + ["sub_week"], observed=True)
                .agg(**{f"n_sub_{atype}": ("id_assessment", "size"),
                        f"days_early_{atype}": ("days_early_clip", "mean"),
                        f"score_{atype}": ("score", "mean"),
                        f"n_late_{atype}": ("is_late", "sum")}).reset_index()
                .rename(columns={"sub_week": "week"}))
        wk = wk.merge(part, on=KEY + ["week"], how="outer")

    cal = (assess.groupby(["code_module", "code_presentation", "due_week"])
           .agg(n_assess_due=("id_assessment", "size"),
                weight_due=("weight", "sum")).reset_index()
           .rename(columns={"due_week": "week"}))
    for atype in ["TMA", "CMA", "Exam"]:
        c = (assess[assess.assessment_type == atype]
             .groupby(["code_module", "code_presentation", "due_week"])
             .size().reset_index(name=f"n_due_{atype}")
             .rename(columns={"due_week": "week"}))
        cal = cal.merge(c, on=["code_module", "code_presentation", "week"], how="outer")
    return wk, cal, assess


# -------------------------------------------------------------------------- the grid
def main():
    t0 = time.time()
    courses = pd.read_csv(RAW_DIR / "courses.csv")
    info = pd.read_csv(RAW_DIR / "studentInfo.csv")
    reg = pd.read_csv(RAW_DIR / "studentRegistration.csv")
    vle = load_vle()

    _log("streaming studentVle.csv ...")
    act, days, sites, pre = stream_student_vle(vle)
    _log(f"  activity rows {len(act):,}; student-week-days {len(days):,}")

    # ---- per student-presentation-week aggregates
    wide = (act.pivot_table(index=KEY + ["week"], columns="activity_type",
                            values="clicks", aggfunc="sum", fill_value=0)
            .reset_index())
    for a in ACTIVITY_TYPES:
        if a not in wide.columns:
            wide[a] = 0
    wide = wide.rename(columns={a: f"clicks_{a}" for a in ACTIVITY_TYPES})

    ev = act.groupby(KEY + ["week"], observed=True).agg(
        n_events=("events", "sum"), n_types_used=("activity_type", "nunique")).reset_index()
    ad = days.groupby(KEY + ["week"], observed=True).size().reset_index(name="n_active_days")
    ns = sites.groupby(KEY + ["week"], observed=True).size().reset_index(name="n_sites")

    # Revisit / breadth features. OULAD has no within-day order, but whether a site
    # is seen for the first time or revisited in a later week IS computable and is the
    # only navigation-style signal available (used below as a sequential/global proxy).
    first_seen = (sites.groupby(KEY + ["id_site"], observed=True).week.min()
                  .rename("first_week").reset_index())
    sites = sites.merge(first_seen, on=KEY + ["id_site"], how="left")
    sites["is_new"] = (sites.week == sites.first_week).astype("int8")
    nr = (sites.groupby(KEY + ["week"], observed=True)
          .agg(n_new_sites=("is_new", "sum")).reset_index())
    ns = ns.merge(nr, on=KEY + ["week"], how="left")
    ns["n_repeat_sites"] = ns.n_sites - ns.n_new_sites

    obs = wide.merge(ev, on=KEY + ["week"]).merge(ad, on=KEY + ["week"]).merge(
        ns, on=KEY + ["week"])
    click_cols = [f"clicks_{a}" for a in ACTIVITY_TYPES]
    obs["clicks_total"] = obs[click_cols].sum(axis=1)

    # ---- dense grid: every enrolled student-presentation x every course week
    courses["max_week"] = np.floor(
        (courses.module_presentation_length - 1) / DAYS_PER_WEEK).astype(int)
    obs_max = obs.groupby(["code_module", "code_presentation"]).week.max().rename("obs_max_week")
    courses = courses.merge(obs_max, on=["code_module", "code_presentation"], how="left")
    LOG["clicks_after_course_end"] = int(
        obs.merge(courses[["code_module", "code_presentation", "max_week"]],
                  on=["code_module", "code_presentation"])
        .query("week > max_week").clicks_total.sum())
    # grid stops at the official presentation length; later activity is kept in
    # weekly_activity_observed only (reported above, excluded from the grid).
    enrol = info[KEY].drop_duplicates()
    enrol = enrol.merge(courses[["code_module", "code_presentation", "max_week",
                                 "module_presentation_length"]],
                        on=["code_module", "code_presentation"], how="left")
    grid = enrol.loc[enrol.index.repeat(enrol.max_week + 1)].copy()
    grid["week"] = grid.groupby(KEY, observed=True).cumcount().astype("int16")

    weekly = grid.merge(obs, on=KEY + ["week"], how="left")
    fill = click_cols + ["n_events", "n_types_used", "n_active_days", "n_sites",
                         "n_new_sites", "n_repeat_sites", "clicks_total"]
    weekly[fill] = weekly[fill].fillna(0)

    # ---- assessments
    aw, cal, assess = build_assessments(
        pd.read_csv(RAW_DIR / "courses.csv"))
    weekly = weekly.merge(aw, on=KEY + ["week"], how="left")
    weekly = weekly.merge(cal, on=["code_module", "code_presentation", "week"], how="left")
    for c in ["n_submitted", "n_late", "n_banked", "n_assess_due", "weight_due",
              "sum_weight"] + [f"n_sub_{t}" for t in ("TMA", "CMA", "Exam")] + \
             [f"n_late_{t}" for t in ("TMA", "CMA", "Exam")] + \
             [f"n_due_{t}" for t in ("TMA", "CMA", "Exam")]:
        weekly[c] = weekly[c].fillna(0)
    weekly["submitted_this_week"] = (weekly.n_submitted > 0).astype("int8")
    weekly["assessment_due_this_week"] = (weekly.n_assess_due > 0).astype("int8")

    # ---- registration flags
    weekly = weekly.merge(reg, on=KEY, how="left")
    unreg_week = np.floor(weekly.date_unregistration / DAYS_PER_WEEK)
    weekly["after_unregistration"] = (
        weekly.date_unregistration.notna() & (weekly.week > unreg_week)).astype("int8")

    # ---- FSLSM dimension sums (Nazempour mapping)
    for dim, types in FSLSM_MAPPING.items():
        weekly[f"dim_{dim}"] = weekly[[f"clicks_{a}" for a in types]].sum(axis=1)
    weekly["dim_unmapped"] = weekly.clicks_total - weekly[
        [f"dim_{d}" for d in FSLSM_MAPPING]].sum(axis=1)

    weekly["active_week"] = (weekly.clicks_total > 0).astype("int8")
    # depth vs breadth ratios (NaN when the week is inactive)
    denom = weekly.n_sites.replace(0, np.nan)
    weekly["clicks_per_site"] = weekly.clicks_total / denom
    weekly["clicks_per_active_day"] = weekly.clicks_total / weekly.n_active_days.replace(0, np.nan)
    weekly["repeat_site_ratio"] = weekly.n_repeat_sites / denom
    weekly = weekly.sort_values(KEY + ["week"]).reset_index(drop=True)

    # ---- student-presentation level table
    sp = (weekly.groupby(KEY, observed=True)
          .agg(n_weeks_grid=("week", "size"),
               n_active_weeks=("active_week", "sum"),
               clicks_total=("clicks_total", "sum"),
               n_submitted=("n_submitted", "sum")).reset_index())
    act_wk = weekly.loc[weekly.active_week == 1].groupby(KEY, observed=True).week.agg(
        first_active_week="min", last_active_week="max").reset_index()
    sp = sp.merge(act_wk, on=KEY, how="left")
    sp = sp.merge(info, on=KEY, how="left").merge(reg, on=KEY, how="left")
    sp["presentation_year"] = sp.code_presentation.str[:4].astype(int)
    sp["presentation_term"] = sp.code_presentation.str[4:]

    pre_sp = pre.groupby(KEY, observed=True).clicks.sum().rename("precourse_clicks")
    sp = sp.merge(pre_sp, on=KEY, how="left")
    sp["precourse_clicks"] = sp.precourse_clicks.fillna(0)

    # ---- write
    weekly.to_parquet(PROC_DIR / "weekly_activity.parquet", index=False)
    obs.to_parquet(PROC_DIR / "weekly_activity_observed.parquet", index=False)
    sp.to_parquet(PROC_DIR / "student_presentation.parquet", index=False)
    pre.to_parquet(PROC_DIR / "precourse_activity.parquet", index=False)
    assess.to_parquet(PROC_DIR / "assessment_calendar.parquet", index=False)

    # site inventory: how much material of each activity type each presentation offers,
    # and how many sites carry a scheduled week (week_from/week_to are mostly missing).
    inv = (vle.assign(has_schedule=vle.week_from.notna())
           .groupby(["code_module", "code_presentation", "activity_type"])
           .agg(n_sites=("id_site", "size"),
                n_sites_with_schedule=("has_schedule", "sum")).reset_index())
    inv.to_parquet(PROC_DIR / "site_inventory.parquet", index=False)
    LOG["vle_sites_with_week_from"] = int(vle.week_from.notna().sum())
    LOG["share_vle_sites_with_week_from"] = float(vle.week_from.notna().mean())

    LOG.update(dict(
        weekly_rows=int(len(weekly)),
        weekly_observed_rows=int(len(obs)),
        student_presentations=int(len(sp)),
        unique_students=int(sp.id_student.nunique()),
        runtime_seconds=round(time.time() - t0, 1)))
    with open(RESULTS_DIR / "build_weekly_log.json", "w") as f:
        json.dump(LOG, f, indent=2)
    _log(json.dumps(LOG, indent=2))


if __name__ == "__main__":
    main()
