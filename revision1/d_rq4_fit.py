"""Analysis D4: absolute and incremental
in-sample fit of the paper's RQ4 logistic models (run_outcomes.py), same frame and formula.

Models (unit = student-presentation of the 19,384 modelling cohort; outcome success =
Pass/Distinction vs Fail/Withdrawn; all continuous terms z-scored; module FE + year dummy):
  FE_only            module FE + year                                  (reference)
  V_volume_only      FE + log clicks + active weeks + submissions
  M1_indicator_only  FE + indicator
  M2_volume_controlled FE + volume + indicator
Each indicator's models are fitted on the rows where that indicator is defined, so M2 and
V_volume_only are nested on identical rows; V_volume_only on all rows is also reported.
Fit measures (in-sample, unpenalised statsmodels Logit; coefficients do not depend on the
covariance choice): log-likelihood, intercept-only null log-likelihood, McFadden R2,
Tjur R2 (mean fitted p among successes minus among failures), AUC, and for M2 the change
in McFadden R2 / AUC / Tjur R2 relative to V_volume_only on the same rows, with a
likelihood-ratio test (1 df).

Run:  .venv/bin/python revision1/d_rq4_fit.py      (about 1 min)
Out:  results/revision1/D_rq4_fit.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

from common import INDICES3, OUT
import run_outcomes as ro

VOL = ["log_clicks", "active_weeks", "submissions"]


def fit(d, terms):
    X = pd.DataFrame({t: ro.z(d[t]) for t in terms}, index=d.index)
    X = pd.concat([X, pd.get_dummies(d.code_module, prefix="mod", drop_first=True).astype(float),
                   (d.year == 2014).astype(float).rename("year_2014")], axis=1)
    X = sm.add_constant(X).to_numpy(float)
    y = d.success.to_numpy()
    r = sm.Logit(y, X).fit(disp=0)
    p = r.predict(X)
    return r, dict(n=int(len(d)), events=int(y.sum()), non_events=int(len(y) - y.sum()),
                   n_params=int(X.shape[1]), loglik=float(r.llf), null_loglik=float(r.llnull),
                   mcfadden_r2=float(r.prsquared),
                   tjur_r2=float(p[y == 1].mean() - p[y == 0].mean()),
                   auc_insample=float(roc_auc_score(y, p)))


def main():
    df = ro.build_frame()
    rows = []
    _, s = fit(df.dropna(subset=VOL), VOL)
    rows.append(dict(indicator="(none)", model="V_volume_only", rows="all_cohort_rows", **s))
    _, s = fit(df.dropna(subset=VOL), [])
    rows.append(dict(indicator="(none)", model="FE_only", rows="all_cohort_rows", **s))
    for i in INDICES3:
        ind = f"rule_{i}"
        d = df.dropna(subset=[ind] + VOL)
        res = {}
        for name, terms in [("FE_only", []), ("V_volume_only", VOL),
                            ("M1_indicator_only", [ind]),
                            ("M2_volume_controlled", [ind] + VOL)]:
            r, s = fit(d, terms)
            res[name] = (r, s)
            rows.append(dict(indicator=ind, model=name, rows=f"{ind}_defined", **s))
        (r2, s2), (rv, sv) = res["M2_volume_controlled"], res["V_volume_only"]
        lr = 2 * (r2.llf - rv.llf)
        rows[-1].update(delta_mcfadden_vs_volume_only=s2["mcfadden_r2"] - sv["mcfadden_r2"],
                        delta_auc_vs_volume_only=s2["auc_insample"] - sv["auc_insample"],
                        delta_tjur_vs_volume_only=s2["tjur_r2"] - sv["tjur_r2"],
                        lr_stat_vs_volume_only=float(lr),
                        lr_p_vs_volume_only=float(chi2.sf(lr, 1)))
        (r1, s1), (rf, sf) = res["M1_indicator_only"], res["FE_only"]
        rows[-2].update(delta_mcfadden_vs_fe_only=s1["mcfadden_r2"] - sf["mcfadden_r2"],
                        delta_auc_vs_fe_only=s1["auc_insample"] - sf["auc_insample"])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "D_rq4_fit.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
