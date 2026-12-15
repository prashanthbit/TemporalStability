"""Analysis D: do lagged indicator trajectories add OUT-OF-SAMPLE
information about the final outcome beyond module, volume and assessment participation,
at a fixed decision point? Plus the paper's RQ4 logistic models refitted with
learner-clustered standard errors.

Part 1 - decision point D in {8, 16} (features from weeks 0..D-1 only):
  cohort   six shared modules; student-presentations NOT unregistered before day 7*D;
           >= 1 active week in weeks 0..D-1; learners in both years keep their 2013
           presentation only (dataset.py rule). Main cohort is defined with information
           available at D (unlike the paper's >= 8-active-weeks-over-the-course rule);
           the paper's modelling cohort (19,384) intersected with the same at-D filter is
           a sensitivity analysis.
  outcome  success = Pass/Distinction vs Fail/Withdrawn (state coding, main);
           sensitivity: Withdrawn excluded (Pass/Distinction vs Fail).
  split    fit on 2013 presentations, evaluate on 2014.
  models   logistic regression (sklearn, lbfgs, C = 1e4 i.e. effectively unpenalised,
           features standardised on 2013):
    base          module + presentation-term dummies, log1p(clicks), active weeks,
                  assessment submissions (all up to D)
    base_clicktraj base + mean / last / OLS slope of weekly log1p(clicks) (a volume-
                  trajectory control with the same number of summary statistics)
    base_idx      base + for each of the 3 indices: mean, last defined value, OLS slope
                  over defined weeks, + a "never defined" flag (values set to 0)
    base_clicktraj_idx  both
  metrics  test AUC, Brier, test log-loss; McFadden pseudo-R2 in-sample (2013) and
           out-of-sample (2014, null = 2013 base rate); delta-AUC vs base (and vs
           base_clicktraj) with a learner-clustered bootstrap 95% CI (2,000 resamples of
           2014 id_student, models NOT refitted - the CI is for the test-sample AUC
           difference).

Part 2 - run_outcomes.py (paper RQ4) refitted: same frame (run_outcomes.build_frame), same
model formula; covariance HC1 (paper) vs cluster-robust by id_student.

Feature fixes (version 1.1.0): part 1 builds its own features (no dataset.py
tabular matrix, no delta__week_norm, float64 z-scoring) and is unaffected. Part 2's
pred_<index> uses the paper's saved XGBoost predictions (original features); a
pred_fixed_<index> variant from the refitted XGBoost is added. Run C first.

Run:  .venv/bin/python revision1/d_outcomes_decision_point.py [1] [2]   (~25 min; part 2 ~1 min)
Out:  results/revision1/D_decision_point_auc.csv, D_decision_point_delta_auc.csv,
      D_decision_point_cohort.csv, D_rq4_cluster_robust.csv, D_rq4_aggregation_note.json
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from common import INDICES3, OUT, PROC_DIR, SEED

KEY = ["code_module", "code_presentation", "id_student"]
MODULES = ["AAA", "BBB", "DDD", "EEE", "FFF", "GGG"]
N_BOOT = 2000


def slope(weeks, vals):
    if len(vals) < 2:
        return 0.0
    w = weeks - weeks.mean()
    den = (w ** 2).sum()
    return float((w * (vals - vals.mean())).sum() / den) if den > 0 else 0.0


def build(D):
    sp = pd.read_parquet(PROC_DIR / "student_presentation.parquet")
    sp = sp[sp.code_module.isin(MODULES)].copy()
    wk = pd.read_parquet(PROC_DIR / "weekly_activity.parquet",
                         columns=KEY + ["week", "clicks_total", "active_week", "n_submitted"])
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet",
                          columns=KEY + ["week"] + [f"idx_{i}" for i in INDICES3])
    wk = wk[wk.code_module.isin(MODULES) & (wk.week < D)]
    lab = lab[lab.code_module.isin(MODULES) & (lab.week < D)]
    flow = {"D": D, "six_module_student_presentations": int(len(sp))}
    sp = sp[~(sp.date_unregistration < 7 * D)]
    flow["not_unregistered_before_D"] = int(len(sp))
    vol = wk.groupby(KEY, observed=True).agg(clicks=("clicks_total", "sum"),
                                             active_weeks=("active_week", "sum"),
                                             submissions=("n_submitted", "sum")).reset_index()
    sp = sp.merge(vol, on=KEY, how="left")
    sp = sp[sp.active_weeks.fillna(0) >= 1]
    flow["active_at_least_1_week_before_D"] = int(len(sp))
    yrs = sp.groupby("id_student").presentation_year.nunique()
    both = set(yrs[yrs > 1].index)
    sp = sp[~(sp.id_student.isin(both) & (sp.presentation_year == 2014))].copy()
    flow["after_cross_year_rule"] = int(len(sp))
    flow["n_2013"] = int((sp.presentation_year == 2013).sum())
    flow["n_2014"] = int((sp.presentation_year == 2014).sum())
    flow["final_result_2014"] = sp[sp.presentation_year == 2014].final_result.value_counts().to_dict()

    # click trajectory and index trajectories over weeks 0..D-1
    wk = wk.merge(sp[KEY], on=KEY)
    wk["lc"] = np.log1p(wk.clicks_total)
    ct = []
    for k, g in wk.sort_values("week").groupby(KEY, observed=True):
        ct.append((*k, g.lc.mean(), g.lc.iloc[-1], slope(g.week.to_numpy(float),
                                                         g.lc.to_numpy())))
    ct = pd.DataFrame(ct, columns=KEY + ["lc_mean", "lc_last", "lc_slope"])
    lab = lab.merge(sp[KEY], on=KEY).sort_values("week")
    it = []
    for k, g in lab.groupby(KEY, observed=True):
        r = list(k)
        for i in INDICES3:
            v = g[["week", f"idx_{i}"]].dropna()
            if len(v):
                r += [v[f"idx_{i}"].mean(), v[f"idx_{i}"].iloc[-1],
                      slope(v.week.to_numpy(float), v[f"idx_{i}"].to_numpy()), 0.0]
            else:
                r += [0.0, 0.0, 0.0, 1.0]
        it.append(r)
    icols = [f"{i}_{s}" for i in INDICES3 for s in ["mean", "last", "slope", "undefined"]]
    it = pd.DataFrame(it, columns=KEY + icols)
    df = sp.merge(ct, on=KEY, how="left").merge(it, on=KEY, how="left")
    df[["lc_mean", "lc_last", "lc_slope"] + icols] = df[
        ["lc_mean", "lc_last", "lc_slope"] + icols].fillna(0.0)
    df["log_clicks"] = np.log1p(df.clicks)
    df["term"] = df.code_presentation.str[-1]
    df["success"] = df.final_result.isin(["Pass", "Distinction"]).astype(int)
    mp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")[KEY]
    df["in_paper_model_cohort"] = df.set_index(KEY).index.isin(mp.set_index(KEY).index)
    return df, flow, icols


def design(df, cols):
    X = pd.concat([df[cols].astype(float),
                   pd.get_dummies(df.code_module, prefix="mod", drop_first=True).astype(float),
                   (df.term == "J").astype(float).rename("term_J")], axis=1)
    return X


def fit_eval(df, cols):
    tr, te = df.presentation_year == 2013, df.presentation_year == 2014
    X = design(df, cols)
    X = X.astype(np.float64)
    mu, sd = X[tr].mean(), X[tr].std()
    const = sd < 1e-6                       # feature fix 1: constants -> 0
    Xs = ((X - mu) / sd.where(~const, 1.0)).to_numpy()
    Xs[:, const.to_numpy()] = 0.0
    y = df.success.to_numpy()
    m = LogisticRegression(C=1e4, max_iter=10000).fit(Xs[tr], y[tr])
    p = m.predict_proba(Xs)[:, 1]
    base_tr = y[tr].mean()
    ll = lambda yy, pp: float(np.sum(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    return p, dict(n_train=int(tr.sum()), n_test=int(te.sum()), n_features=Xs.shape[1],
                   test_auc=float(roc_auc_score(y[te], p[te])),
                   test_brier=float(brier_score_loss(y[te], p[te])),
                   test_logloss=float(log_loss(y[te], p[te])),
                   mcfadden_r2_insample=1 - ll(y[tr], pc[tr]) / ll(y[tr], np.full(tr.sum(), base_tr)),
                   mcfadden_r2_test=1 - ll(y[te], pc[te]) / ll(y[te], np.full(te.sum(), base_tr)),
                   test_success_rate=float(y[te].mean()))


def part1():
    rng = np.random.default_rng(SEED)
    res, deltas, flows = [], [], []
    for D in (8, 16):
        df0, flow, icols = build(D)
        flows.append(flow)
        base = ["log_clicks", "active_weeks", "submissions"]
        ctr = ["lc_mean", "lc_last", "lc_slope"]
        specs = {"base": base, "base_clicktraj": base + ctr, "base_idx": base + icols,
                 "base_clicktraj_idx": base + ctr + icols}
        for cohort in ["decision_point", "paper_model_cohort_at_D"]:
            for coding in ["state_withdrawn_as_fail", "withdrawn_excluded"]:
                df = df0 if cohort == "decision_point" else df0[df0.in_paper_model_cohort]
                if coding == "withdrawn_excluded":
                    df = df[df.final_result != "Withdrawn"]
                df = df.reset_index(drop=True)
                P = {}
                for name, cols in specs.items():
                    P[name], r = fit_eval(df, cols)
                    res.append(dict(decision_week=D, cohort=cohort, outcome_coding=coding,
                                    model=name, **r))
                te = (df.presentation_year == 2014).to_numpy()
                y = df.success.to_numpy()[te]
                ids = df.id_student.to_numpy()[te]
                u, g = np.unique(ids, return_inverse=True)
                Wb = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=N_BOOT)
                for a, b in [("base_idx", "base"), ("base_clicktraj", "base"),
                             ("base_clicktraj_idx", "base_clicktraj"),
                             ("base_clicktraj_idx", "base")]:
                    pa, pb = P[a][te], P[b][te]
                    d = np.empty(N_BOOT)
                    for k in range(N_BOOT):
                        w = Wb[k][g].astype(float)
                        d[k] = roc_auc_score(y, pa, sample_weight=w) - \
                            roc_auc_score(y, pb, sample_weight=w)
                    deltas.append(dict(decision_week=D, cohort=cohort, outcome_coding=coding,
                                       model=a, reference=b, n_test=int(te.sum()),
                                       n_test_learners=int(len(u)),
                                       delta_auc=float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
                                       boot_ci_low=float(np.percentile(d, 2.5)),
                                       boot_ci_high=float(np.percentile(d, 97.5)),
                                       delta_brier=float(brier_score_loss(y, pa) -
                                                         brier_score_loss(y, pb))))
                print(f"D={D} {cohort} {coding} done", flush=True)
    pd.DataFrame(res).to_csv(OUT / "D_decision_point_auc.csv", index=False)
    pd.DataFrame(deltas).to_csv(OUT / "D_decision_point_delta_auc.csv", index=False)
    with open(OUT / "D_decision_point_cohort.json", "w") as f:
        json.dump(flows, f, indent=2, default=str)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(res)[["decision_week", "cohort", "outcome_coding", "model", "n_test",
                             "test_auc", "test_brier", "mcfadden_r2_insample",
                             "mcfadden_r2_test"]].to_string(index=False))
    print(pd.DataFrame(deltas).to_string(index=False))


def part2():
    """Paper RQ4 models with HC1 (as published) vs learner-clustered SEs."""
    import run_outcomes as ro
    from common import SEEDS3, fix_task  # noqa: F401
    from dataset import load_task
    df = ro.build_frame()
    # pred_fixed_<index>: same aggregation as pred_<index> but from the XGBoost refitted on
    # the FIXED features (c_transparent_baselines.py, seed 20260928)
    for target in INDICES3:
        f = OUT / "preds" / f"{target}__full_fixed__xgboost__{SEEDS3[0]}.npy"
        if not f.exists():
            continue
        tk = load_task(target, mode="full")
        r = tk["rows"][tk["split"] == "test"].copy()
        r["pred"] = np.load(f)
        if target == "sensing_intuitive":
            r = r[r.code_module.isin(["DDD", "FFF", "GGG"])]
        g = r.groupby("sp_index").pred.mean().rename(f"pred_fixed_{target}").reset_index()
        df = df.merge(g, on="sp_index", how="left")
    rows = []
    for target in INDICES3:
        for kind in ("rule", "pred", "pred_fixed"):
            if f"{kind}_{target}" not in df:
                continue
            ind = f"{kind}_{target}"
            for label, controls in [("M1_indicator_only", []),
                                    ("M2_volume_controlled",
                                     ["log_clicks", "active_weeks", "submissions"])]:
                d = df[[ind, "success", "code_module", "year", "id_student"] + controls].dropna()
                if len(d) < 200:
                    continue
                X = pd.DataFrame({ind: ro.z(d[ind])})
                for c in controls:
                    X[c] = ro.z(d[c])
                X = pd.concat([X, pd.get_dummies(d.code_module, prefix="mod", drop_first=True)
                               .astype(float), (d.year == 2014).astype(float).rename("year_2014")],
                              axis=1)
                X = sm.add_constant(X).to_numpy(float)
                names = ["const", ind] + controls
                for cov, kw in [("HC1", {}),
                                ("cluster_id_student",
                                 {"cov_kwds": {"groups": pd.factorize(d.id_student)[0]}})]:
                    r = sm.Logit(d.success.to_numpy(), X).fit(
                        disp=0, cov_type="HC1" if cov == "HC1" else "cluster", **kw)
                    for term in [ind] + controls:
                        i = names.index(term)
                        b, se = r.params[i], r.bse[i]
                        rows.append(dict(model=label, indicator=ind, term=term, cov_type=cov,
                                         n=len(d), n_clusters=int(d.id_student.nunique()),
                                         max_rows_per_learner=int(d.id_student.value_counts().max()),
                                         odds_ratio=float(np.exp(b)), se_log_or=float(se),
                                         ci_low=float(np.exp(b - 1.96 * se)),
                                         ci_high=float(np.exp(b + 1.96 * se)),
                                         p_value=float(r.pvalues[i]),
                                         mcfadden_r2=float(r.prsquared)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "D_rq4_cluster_robust.csv", index=False)
    note = {
        "rule_<index>": "mean of the rule-derived weekly bipolar index over ALL weeks of the "
                        "presentation in which it is defined (weeks 0..end; retrospective, "
                        "includes weeks after any decision point); all six modules, "
                        "including sensing_intuitive outside DDD/FFF/GGG",
        "pred_<index>": "mean predicted class (0/1/2) of the paper's XGBoost (seed 20260928) "
                        "over the 2014 test weeks of the presentation; sensing_intuitive "
                        "restricted to DDD/FFF/GGG (ORIGINAL features, before the "
                        "standardisation / delta__week_norm fixes)",
        "pred_fixed_<index>": "same aggregation, predictions of the XGBoost refitted on the "
                              "fixed features (revision1/c_transparent_baselines.py, seed "
                              "20260928)",
        "unit": "student-presentation in the 19,384 modelling cohort (>= 8 active weeks over "
                "the whole presentation); learners in both years keep 2013 only, but a "
                "learner can still hold several presentations in one year",
        "outcome": "success = Pass or Distinction; Withdrawn and Fail = 0",
        "controls": "log1p(total clicks), active weeks, n assessments submitted, all over the "
                    "whole presentation; module FE + year dummy; all continuous terms z-scored",
        "published_covariance": "HC1 (heteroskedasticity-robust, NOT clustered)",
        "n_rows": int(len(df)), "n_learners": int(df.id_student.nunique()),
    }
    with open(OUT / "D_rq4_aggregation_note.json", "w") as f:
        json.dump(note, f, indent=2)
    piv = out[out.term == out.indicator].pivot_table(
        index=["model", "indicator"], columns="cov_type",
        values=["odds_ratio", "ci_low", "ci_high", "se_log_or"])
    print(piv.round(4).to_string())


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["1", "2"]
    if "1" in parts:
        part1()
    if "2" in parts:
        part2()
