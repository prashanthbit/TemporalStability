"""RQ4: association between the weekly FSLSM indicators and final_result, with effect
sizes and confidence intervals, before and after controlling for activity volume.

Unit of analysis: student-presentation. Outcome: success = final_result in
{Pass, Distinction} (Withdrawn and Fail are the negative class; a sensitivity analysis
excluding Withdrawn is also reported).

Indicators
  rule_<index>   mean of the rule-derived weekly bipolar index over the weeks where it is
                 defined (all student-presentations in the modelling cohort)
  pred_<index>   mean predicted class (0/1/2) from the reported XGBoost model, available
                 for the 2014 test instances only

Effect sizes
  Hedges' g between successful and unsuccessful students, with a 95% CI
  Logistic regression odds ratios per 1 SD of the indicator, with 95% CI (HC1 robust SEs):
    M1  indicator + module fixed effects + year
    M2  M1 + volume controls (log total clicks, active weeks, submissions)
  The volume controls' own odds ratios are reported in the same table, so it is visible
  whether the indicator survives once "active learners click more" is accounted for.

Run:  python run_outcomes.py     (about 1 minute)
Out:  results/rq4_effect_sizes.csv, rq4_logistic_models.csv, rq4_summary.json,
      fig_rq4_effects.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import PROC_DIR, RESULTS_DIR, SEED
from dataset import BASE_INDEX, load_task
from harness import PRED_DIR, SEEDS

np.seterr(all="ignore")
INDICES3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
BIPOLAR_MODULES = ["DDD", "FFF", "GGG"]
SUCCESS = {"Pass", "Distinction"}


def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp
    g = d * (1 - 3 / (4 * (na + nb) - 9))
    se = np.sqrt((na + nb) / (na * nb) + g ** 2 / (2 * (na + nb - 2)))
    return g, g - 1.96 * se, g + 1.96 * se, se


def build_frame():
    """One row per student-presentation with rule-derived and predicted indicators."""
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    sp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")
    key = ["code_module", "code_presentation", "id_student"]
    rule = (lab.groupby(key)[[f"idx_{i}" for i in INDICES3]].mean()
            .rename(columns={f"idx_{i}": f"rule_{i}" for i in INDICES3}).reset_index())
    n_def = (lab.groupby(key)[[f"idx_{i}" for i in INDICES3]].count()
             .rename(columns={f"idx_{i}": f"ndef_{i}" for i in INDICES3}).reset_index())
    df = sp.merge(rule, on=key, how="left").merge(n_def, on=key, how="left")

    for target in INDICES3:
        tk = load_task(target, mode="full")
        te = tk["split"] == "test"
        rows = tk["rows"][te].copy()
        mods = BIPOLAR_MODULES if target == "sensing_intuitive" else None
        f = PRED_DIR / f"{target}__full__xgboost__{SEEDS[0]}.npy"
        if not f.exists():
            continue
        rows["pred"] = np.load(f)
        if mods:
            rows = rows[rows.code_module.isin(mods)]
        g = (rows.groupby("sp_index").pred.agg(["mean", "size"])
             .rename(columns={"mean": f"pred_{target}", "size": f"npred_{target}"})
             .reset_index())
        df = df.merge(g, on="sp_index", how="left")

    df["success"] = df.final_result.isin(SUCCESS).astype(int)
    df["not_withdrawn"] = (df.final_result != "Withdrawn").astype(int)
    df["log_clicks"] = np.log1p(df.clicks_total)
    df["active_weeks"] = df.n_active_weeks
    df["submissions"] = df.n_submitted
    df["year"] = df.presentation_year
    return df


def z(s):
    return (s - s.mean()) / s.std(ddof=0)


def logit_or(df, indicator, controls, label):
    d = df[[indicator, "success", "code_module", "year"] + controls].dropna()
    if len(d) < 200:
        return None
    X = pd.DataFrame({indicator: z(d[indicator])})
    for c in controls:
        X[c] = z(d[c])
    X = pd.concat([X, pd.get_dummies(d.code_module, prefix="mod", drop_first=True)
                   .astype(float), (d.year == 2014).astype(float).rename("year_2014")],
                  axis=1)
    X = sm.add_constant(X)
    res = sm.Logit(d.success.to_numpy(), X.to_numpy(dtype=float)).fit(
        disp=0, cov_type="HC1")
    names = list(X.columns)
    out = []
    for term in [indicator] + controls:
        i = names.index(term)
        b, se = res.params[i], res.bse[i]
        out.append(dict(model=label, indicator=indicator, term=term, n=len(d),
                        odds_ratio=float(np.exp(b)),
                        ci_low=float(np.exp(b - 1.96 * se)),
                        ci_high=float(np.exp(b + 1.96 * se)),
                        p_value=float(res.pvalues[i]),
                        pseudo_r2=float(res.prsquared)))
    return out


def main():
    df = build_frame()
    eff, mods, S = [], [], {"seed": SEED, "success_definition": "Pass or Distinction"}
    S["n_student_presentations"] = int(len(df))
    S["final_result_distribution"] = df.final_result.value_counts().to_dict()
    S["success_rate"] = float(df.success.mean())

    for target in INDICES3:
        for kind in ("rule", "pred"):
            col = f"{kind}_{target}"
            if col not in df:
                continue
            d = df[[col, "success", "not_withdrawn"]].dropna()
            if len(d) < 200:
                continue
            a = d.loc[d.success == 1, col].to_numpy()
            b = d.loc[d.success == 0, col].to_numpy()
            g, lo, hi, se = hedges_g(a, b)
            r = stats.pointbiserialr(d.success, d[col])
            eff.append(dict(indicator=col, n=len(d), n_success=len(a), n_fail=len(b),
                            mean_success=float(a.mean()), mean_fail=float(b.mean()),
                            hedges_g=float(g), g_ci_low=float(lo), g_ci_high=float(hi),
                            point_biserial_r=float(r.statistic),
                            p_value=float(r.pvalue)))
            # sensitivity: drop withdrawn students
            dn = df[df.not_withdrawn == 1][[col, "success"]].dropna()
            if len(dn) > 200:
                g2, lo2, hi2, _ = hedges_g(dn.loc[dn.success == 1, col].to_numpy(),
                                           dn.loc[dn.success == 0, col].to_numpy())
                eff[-1].update(hedges_g_excl_withdrawn=float(g2),
                               g_excl_withdrawn_ci_low=float(lo2),
                               g_excl_withdrawn_ci_high=float(hi2),
                               n_excl_withdrawn=int(len(dn)))
            for label, ctrl in [("M1_indicator_only", []),
                                ("M2_volume_controlled",
                                 ["log_clicks", "active_weeks", "submissions"])]:
                o = logit_or(df, col, ctrl, label)
                if o:
                    mods.extend(o)

    # the volume variables on their own, for scale
    for v in ["log_clicks", "active_weeks", "submissions"]:
        o = logit_or(df, v, [], "V_volume_alone")
        if o:
            mods.extend(o)

    eff = pd.DataFrame(eff)
    mods = pd.DataFrame(mods)
    eff.to_csv(RESULTS_DIR / "rq4_effect_sizes.csv", index=False)
    mods.to_csv(RESULTS_DIR / "rq4_logistic_models.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    m = mods[(mods.model.isin(["M1_indicator_only", "M2_volume_controlled"])) &
             (mods.term == mods.indicator)]
    labels = m.indicator + " | " + m.model.str[:2]
    ax.errorbar(m.odds_ratio, np.arange(len(m)),
                xerr=[m.odds_ratio - m.ci_low, m.ci_high - m.odds_ratio],
                fmt="o", capsize=3)
    ax.axvline(1.0, color="r", ls="--")
    ax.set_yticks(np.arange(len(m))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("odds ratio of passing per 1 SD of the indicator (95% CI)")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fig_rq4_effects.png", dpi=150)
    plt.close(fig)

    S["effect_sizes"] = eff.to_dict("records")
    S["logistic"] = mods.to_dict("records")
    with open(RESULTS_DIR / "rq4_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)
    print(eff[["indicator", "n", "hedges_g", "g_ci_low", "g_ci_high",
               "point_biserial_r"]].to_string(index=False))
    print()
    print(mods[mods.term == mods.indicator][
        ["model", "indicator", "n", "odds_ratio", "ci_low", "ci_high",
         "pseudo_r2"]].to_string(index=False))
    print()
    print(mods[mods.model == "V_volume_alone"][
        ["indicator", "odds_ratio", "ci_low", "ci_high", "pseudo_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
