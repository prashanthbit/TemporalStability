"""ICC: which value belongs to which cohort/scope, and how the paper's 'ICC' is defined.

The pipeline's ICC is 1 - (within-learner variance share) = between-learner-means share
of total variance (an eta-squared), computed over student-presentations with >= 3 defined
weeks (paper_stats.reliability, label_design.py, mapping_variants.py). This script
reproduces it for every scope the paper mixes and adds, for comparison, the one-way
random-effects ICC(1) (ANOVA estimator with the unbalanced-design k0), which corrects
for the noise that a learner's few weekly values add to their own mean.

Reads : data/processed/weekly_labels.parquet, model_student_presentations.parquet,
        results/reliability.csv, results/label_variance_decomposition.csv
Writes: results/revision1/details/icc_by_scope.csv

Run:  cd code && .venv/bin/python revision1/extract_icc.py
"""
import numpy as np
import pandas as pd

from extract_common import KEY, PROC_DIR, RESULTS_DIR, out

IDX = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]


def stats(d, col):
    g = d.groupby(KEY, observed=True)[col]
    n = g.size()
    keep = n[n >= 3].index
    d = d.set_index(KEY).loc[keep].reset_index()
    g = d.groupby(KEY, observed=True)[col]
    x = d[col]
    within = float(((x - g.transform("mean")) ** 2).mean())
    total = float(((x - x.mean()) ** 2).mean())
    ni = g.size().to_numpy().astype(float)
    a, N = len(ni), ni.sum()
    means = g.mean().to_numpy()
    ssb = float((ni * (means - x.mean()) ** 2).sum())
    ssw = float(((x - g.transform("mean")) ** 2).sum())
    msb, msw = ssb / (a - 1), ssw / (N - a)
    k0 = (N - (ni ** 2).sum() / N) / (a - 1)
    icc1 = (msb - msw) / (msb + (k0 - 1) * msw)
    return dict(n_student_presentations=int(a), n_student_weeks=int(N),
                mean_weeks_per_sp=float(ni.mean()), k0=float(k0),
                share_within=within / total, paper_icc_1_minus_within=1 - within / total,
                icc1_anova=float(icc1))


def main():
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    msp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")
    inm = lab.merge(msp[KEY], on=KEY, how="inner")
    rows = []
    for i in IDX:
        col = f"idx_{i}"
        scopes = [("all OULAD sp, all 7 modules (Table 3 / mapping-robustness scope)", lab),
                  ("modelling cohort (19,384 sp, 6 modules)", inm)]
        if i == "sensing_intuitive":
            scopes += [("all OULAD sp, DDD/FFF/GGG only ('canonical' in reliability.csv)",
                        lab[lab.code_module.isin(["DDD", "FFF", "GGG"])]),
                       ("modelling cohort, DDD/FFF/GGG (Table 4 scope)",
                        inm[inm.code_module.isin(["DDD", "FFF", "GGG"])])]
        for name, d in scopes:
            d = d.loc[d[col].notna(), KEY + [col]]
            rows.append(dict(index=i, scope=name, **stats(d, col)))
    df = pd.DataFrame(rows)
    rel = pd.read_csv(RESULTS_DIR / "reliability.csv")
    for r in rel.itertuples():
        sc = ("all OULAD sp, all 7 modules (Table 3 / mapping-robustness scope)"
              if r.scope == "all_modules" else
              "all OULAD sp, DDD/FFF/GGG only ('canonical' in reliability.csv)")
        m = (df["index"] == r.index) & (df.scope == sc)
        assert abs(df.loc[m, "paper_icc_1_minus_within"].iloc[0] - r.icc) < 1e-9
    df.to_csv(out("icc_by_scope.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
