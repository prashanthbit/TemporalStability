"""Analysis A: is the within-learner instability explained by the course
schedule (opportunity to interact with each pole) or by thin event support?

Scope and estimators are those of the paper's Table 3 / reliability.csv:
  * weekly indices rebuilt with label_design.build_labels from weekly_activity.parquet
    (identical to weekly_labels.parquet; asserted below), all 7 modules / 22
    presentations ("all_modules"); sensing_intuitive also on DDD/FFF/GGG ("canonical");
  * "learner" = student-presentation; variance decomposition over student-presentations
    with >= 3 defined weeks; within share = mean squared deviation from the learner mean
    divided by mean squared deviation from the grand mean; ICC = 1 - within share (paper
    convention). An unbiased one-way ANOVA ICC(1) is reported alongside, because the
    paper's estimator is biased when learners contribute few weeks (it matters for the
    sparse strata);
  * class-change rate over pairs of CONSECUTIVE CALENDAR weeks (t, t+1) in which both
    weeks are defined, classes from the 2013 tertile cut points of label_design
    (all_modules) or 2013 tertiles refitted inside DDD/FFF/GGG (canonical).

(i) Opportunity adjustment: idx is residualised on module x presentation x week fixed
    effects (r = idx - mean of idx over all defined student-weeks in the same module,
    presentation and week; descriptive, so both years are used). The residuals are then
    decomposed exactly like the raw index. Adjusted classes = tertiles of the 2013
    residuals; adjusted change rate is computed on them. Two schedule-only references
    are added: the change rate if every learner took the cell's modal class, and the
    expected change rate if each learner-week were an independent draw from its cell's
    class distribution (no learner persistence at all).
(ii) Event support = clicks on the two poles in that week (c_A + c_B). Student-week
    strata 1-4, 5-19, 20-49, 50+ (and >=20 cumulative); a week pair is stratified by the
    smaller support of its two weeks. Raw and adjusted statistics per stratum, plus a
    binomial measurement-noise correction (4 p(1-p)/(n-1) per week, weeks with n >= 2) as a
    LOWER bound on sampling noise (clicks are clustered, so true noise is larger).

Run:  .venv/bin/python revision1/a_stability_adjusted.py     (about 2 min)
Out:  results/revision1/A_stability_adjusted.csv  (one row per index x scope x stratum)
      results/revision1/A_change_rates.csv        (pairs; raw, adjusted, schedule refs)
"""
import numpy as np
import pandas as pd

from common import INDICES3, OUT, PROC_DIR
from label_design import build_labels

KEY = ["code_module", "code_presentation", "id_student"]
CELL = ["code_module", "code_presentation", "week"]
BINS = [("1-4", 1, 4), ("5-19", 5, 19), ("20-49", 20, 49), ("50+", 50, 10 ** 9),
        (">=20", 20, 10 ** 9), ("all", 1, 10 ** 9)]


def tertile(x, ref):
    c = np.nanquantile(ref, [1 / 3, 2 / 3])
    out = np.where(np.isnan(x), np.nan, np.where(x <= c[0], 0, np.where(x <= c[1], 1, 2)))
    return out, c


def decompose(d, col):
    """Paper's estimator + ANOVA ICC(1) over student-presentations with >= 3 weeks."""
    d = d[[*KEY, col]].dropna()
    n = d.groupby(KEY, observed=True)[col].transform("size")
    d = d[n >= 3]
    if len(d) < 100:
        return {}
    g = d.groupby(KEY, observed=True)[col]
    mu_i = g.transform("mean")
    x = d[col].to_numpy()
    within = float(((x - mu_i) ** 2).mean())
    total = float(((x - x.mean()) ** 2).mean())
    sizes = g.size().to_numpy()
    k, N = len(sizes), len(x)
    ssw = float(((x - mu_i) ** 2).sum())
    ssb = float((sizes * (g.mean().to_numpy() - x.mean()) ** 2).sum())
    msw, msb = ssw / (N - k), ssb / (k - 1)
    n0 = (N - (sizes ** 2).sum() / N) / (k - 1)
    sb2 = max((msb - msw) / n0, 0.0)
    return dict(n_student_presentations=int(k), n_student_weeks=int(N),
                mean_weeks_per_learner=float(N / k), var_total=total, var_within=within,
                share_within=within / total, icc=1 - within / total,
                icc_anova=sb2 / (sb2 + msw), share_within_anova=1 - sb2 / (sb2 + msw),
                _d=d)


def main():
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    lab = build_labels(w)
    wl = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    chk = lab[KEY + ["week"] + [f"idx_{i}" for i in INDICES3]].merge(
        wl[KEY + ["week"] + [f"idx_{i}" for i in INDICES3] + [f"cls_{i}" for i in INDICES3]],
        on=KEY + ["week"], suffixes=("", "_wl"), validate="one_to_one")
    for i in INDICES3:
        a, b = chk[f"idx_{i}"].to_numpy(), chk[f"idx_{i}_wl"].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-9
    lab = chk.drop(columns=[f"idx_{i}_wl" for i in INDICES3]).merge(
        lab[KEY + ["week"] + [f"{i}_{p}" for i in INDICES3 for p in "ab"]],
        on=KEY + ["week"])
    lab["year"] = lab.code_presentation.str[:4].astype(int)
    lab = lab.sort_values(KEY + ["week"]).reset_index(drop=True)

    vrows, crows = [], []
    for idx in INDICES3:
        for scope, mods in [("all_modules", None), ("canonical", ["DDD", "FFF", "GGG"])]:
            if scope == "canonical" and idx != "sensing_intuitive":
                continue
            d = lab if mods is None else lab[lab.code_module.isin(mods)]
            d = d[KEY + ["week", "year", f"idx_{idx}", f"cls_{idx}", f"{idx}_a",
                         f"{idx}_b"]].copy()
            d.columns = KEY + ["week", "year", "x", "cls_paper", "a", "b"]
            d["support"] = d.a + d.b
            dd = d[d.x.notna()].copy()
            # ---- opportunity adjustment: module x presentation x week fixed effects
            dd["cell_mean"] = dd.groupby(CELL, observed=True).x.transform("mean")
            dd["r"] = dd.x - dd.cell_mean
            # ---- classes
            if scope == "all_modules":
                dd["cls"] = dd.cls_paper
                cuts_raw = None
            else:
                dd["cls"], cuts_raw = tertile(dd.x.to_numpy(), dd.loc[dd.year == 2013, "x"])
            dd["cls_adj"], cuts_adj = tertile(dd.r.to_numpy(), dd.loc[dd.year == 2013, "r"])
            # binomial sampling variance of idx = 2p - 1 (unbiased for n >= 2)
            p = dd.a / dd.support
            dd["noise_var"] = np.where(dd.support >= 2,
                                       4 * p * (1 - p) / (dd.support - 1).clip(lower=1),
                                       np.nan)
            fe_r2 = 1 - dd.r.var(ddof=0) / dd.x.var(ddof=0)

            for name, lo, hi in BINS:
                s = dd[(dd.support >= lo) & (dd.support <= hi)]
                for kind, col in [("raw", "x"), ("adjusted_mpw_fe", "r")]:
                    res = decompose(s, col)
                    if not res:
                        continue
                    used = res.pop("_d")
                    nv = s.loc[used.index, "noise_var"]
                    row = dict(index=idx, scope=scope, support_stratum=name,
                               support_min=lo, support_max=hi if hi < 10 ** 9 else None,
                               series=kind, **res,
                               fe_r2_of_index_full_scope=float(fe_r2) if kind != "raw" else None)
                    # noise correction only where every week has n >= 2 and the stratum
                    # is not the sparsest one (n = 1 weeks have no unbiased estimate)
                    if lo >= 5:
                        mn = float(nv.mean())
                        row.update(binomial_noise_var_mean=mn,
                                   share_within_noise_corrected=(res["var_within"] - mn) /
                                   (res["var_total"] - mn),
                                   icc_noise_corrected=1 - (res["var_within"] - mn) /
                                   (res["var_total"] - mn))
                    vrows.append(row)

            # ---- consecutive calendar-week pairs
            full = d[["code_module", "code_presentation", "id_student", "week"]].merge(
                dd[KEY + ["week", "cls", "cls_adj", "support"]], on=KEY + ["week"],
                how="left")
            full = full.sort_values(KEY + ["week"])
            g = full.groupby(KEY, observed=True)
            for c in ["cls", "cls_adj", "support", "week"]:
                full[f"n_{c}"] = g[c].shift(-1)
            pr = full[(full.n_week == full.week + 1) & full.cls.notna() & full.n_cls.notna()].copy()
            pr["min_support"] = np.minimum(pr.support, pr.n_support)
            # schedule-only references from the cell class distributions
            cd = dd.groupby(CELL, observed=True).cls.value_counts(normalize=True).unstack(fill_value=0)
            cd = cd.reindex(columns=[0.0, 1.0, 2.0], fill_value=0)
            modal = cd.idxmax(axis=1)
            k_t = pd.MultiIndex.from_frame(pr[CELL])
            k_n = pd.MultiIndex.from_arrays([pr.code_module, pr.code_presentation, pr.week + 1])
            Pt, Pn = cd.reindex(k_t).to_numpy(), cd.reindex(k_n).to_numpy()
            pr["indep_change"] = 1 - (Pt * Pn).sum(axis=1)
            pr["modal_change"] = (modal.reindex(k_t).to_numpy() != modal.reindex(k_n).to_numpy()).astype(float)
            for name, lo, hi in BINS:
                q = pr[(pr.min_support >= lo) & (pr.min_support <= hi)]
                if len(q) < 100:
                    continue
                crows.append(dict(
                    index=idx, scope=scope, pair_support_stratum=name, n_pairs=int(len(q)),
                    n_student_presentations=int(q[KEY].drop_duplicates().shape[0]),
                    change_rate_raw=float((q.cls != q.n_cls).mean()),
                    change_rate_adjusted_residual_tertiles=float((q.cls_adj != q.n_cls_adj).mean()),
                    schedule_ref_modal_class_change=float(q.modal_change.mean()),
                    schedule_ref_independent_draws_change=float(q.indep_change.mean()),
                    cuts_raw=None if cuts_raw is None else [round(float(v), 6) for v in cuts_raw],
                    cuts_adjusted_2013_residual_tertiles=[round(float(v), 6) for v in cuts_adj]))
            print(f"done {idx} {scope}: FE R2 = {fe_r2:.3f}", flush=True)

    v = pd.DataFrame(vrows)
    # adjusted within-learner variance expressed as a share of the RAW total variance of
    # the same stratum (how much week-to-week movement is left once the schedule is out)
    rawtot = v[v.series == "raw"].set_index(["index", "scope", "support_stratum"]).var_total
    v["var_within_as_share_of_raw_total"] = [
        r.var_within / rawtot.loc[(r["index"], r.scope, r.support_stratum)]
        for _, r in v.iterrows()]
    c = pd.DataFrame(crows)
    v.to_csv(OUT / "A_stability_adjusted.csv", index=False)
    c.to_csv(OUT / "A_change_rates.csv", index=False)
    pd.set_option("display.width", 250)
    print(v[["index", "scope", "support_stratum", "series", "n_student_presentations",
             "n_student_weeks", "share_within", "icc", "icc_anova",
             "icc_noise_corrected"]].to_string(index=False))
    print(c[["index", "scope", "pair_support_stratum", "n_pairs", "change_rate_raw",
             "change_rate_adjusted_residual_tertiles", "schedule_ref_modal_class_change",
             "schedule_ref_independent_draws_change"]].to_string(index=False))


if __name__ == "__main__":
    main()
