"""Block-weighted vs pooled differences, the paired block scores, and the exact
Wilcoxon details behind every sequence-model comparison quoted in Section 6.

Reads : results/block_scores.csv  (aggregate.py: macro-F1 per module x presentation
        block x seed, recomputed from data/processed/preds)
        results/table_main.csv, results/significance_tests.csv
Writes: results/revision1/details/r13_block_scores_seed_avg.csv
        results/revision1/details/r13_comparisons.csv
        results/revision1/details/r13_summary.json

Run:  cd code && .venv/bin/python revision1/extract_r13_wilcoxon.py
"""
import itertools
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

from extract_common import RESULTS_DIR, dump_json, out

TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]
PAIRS = [("lstm", "persistence"), ("transformer", "persistence"),
         ("lstm", "xgboost"), ("transformer", "xgboost"), ("xgboost", "persistence")]


def exact_null_pvalues(n):
    """All attainable two-sided exact p-values of the signed-rank test, no ties/zeros."""
    ranks = np.arange(1, n + 1)
    sums = np.array([sum(c) for k in range(n + 1)
                     for c in itertools.combinations(ranks, k)])
    tot = n * (n + 1) / 2
    stat = np.minimum(sums, tot - sums)
    vals = np.unique(stat)
    p = [min(1.0, float((stat <= v).mean())) for v in vals]   # already two-sided
    return dict(zip(vals.tolist(), p))


def main():
    bs = pd.read_csv(RESULTS_DIR / "block_scores.csv")
    tm = pd.read_csv(RESULTS_DIR / "table_main.csv")
    tm = tm[tm["mode"] == "full"].set_index(["target", "method"])
    sig = pd.read_csv(RESULTS_DIR / "significance_tests.csv")
    sig = sig[sig.status != "superseded"]

    avg = (bs.groupby(["target", "method", "block"]).macro_f1.agg(["mean", "count"])
           .reset_index().rename(columns={"mean": "macro_f1_seed_avg",
                                          "count": "n_seeds"}))
    wide = avg.pivot_table(index=["target", "block"], columns="method",
                           values="macro_f1_seed_avg").reset_index()
    wide.to_csv(out("r13_block_scores_seed_avg.csv"), index=False)

    nulls = {n: exact_null_pvalues(n) for n in (6, 11)}
    rows = []
    for tgt in TARGETS:
        w = wide[wide.target == tgt].sort_values("block")
        for a, b in PAIRS:
            if a not in w or b not in w or w[a].isna().all():
                continue
            d = (w[a] - w[b]).to_numpy()
            n = len(d)
            res = {}
            for zm in ("wilcox", "pratt", "zsplit"):
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    st, p = wilcoxon(w[a], w[b], zero_method=zm, method="exact"
                                     if zm == "wilcox" else "auto")
                res[zm] = (float(st), float(p), "; ".join(str(x.message)[:80] for x in wl))
            pooled = tm.loc[(tgt, a), "macro_f1_mean"] - tm.loc[(tgt, b), "macro_f1_mean"]
            q = sig[(sig.target == tgt) & (sig.comparison == f"{a} vs {b}")]
            qw = q[q.test == "wilcoxon_blocks_seed_averaged"]
            qb = q[q.test == "bootstrap_learner_clustered"]
            nz = int((np.abs(d) < 1e-12).sum())
            rows.append(dict(
                target=tgt, comparison=f"{a} vs {b}", n_blocks=n,
                in_significance_tests_csv=bool(len(qw)),
                block_weighted_mean_diff=float(d.mean()),
                block_median_diff=float(np.median(d)),
                pooled_instance_level_diff=float(pooled),
                bootstrap_learner_clustered_diff=(float(qb.mean_diff_macro_f1.iloc[0])
                                                  if len(qb) else np.nan),
                bootstrap_ci_low=float(qb.ci_low.iloc[0]) if len(qb) else np.nan,
                bootstrap_ci_high=float(qb.ci_high.iloc[0]) if len(qb) else np.nan,
                n_blocks_a_better=int((d > 0).sum()), n_blocks_b_better=int((d < 0).sum()),
                n_zero_differences=nz,
                wilcoxon_T=res["wilcox"][0], p_exact_wilcox=res["wilcox"][1],
                p_pratt=res["pratt"][1], p_zsplit=res["zsplit"][1],
                scipy_warnings=res["wilcox"][2],
                min_attainable_p=min(nulls[n].values()) if n in nulls else np.nan,
                second_smallest_attainable_p=sorted(set(nulls[n].values()))[1]
                if n in nulls else np.nan,
                p_in_significance_tests_csv=float(qw.p_value.iloc[0]) if len(qw) else np.nan,
                block_diffs=" ".join(f"{x:+.4f}" for x in d)))
    comp = pd.DataFrame(rows)
    comp.to_csv(out("r13_comparisons.csv"), index=False)

    # which sequence model was chosen, and on what?
    choice = {}
    for tgt in TARGETS:
        s = tm.loc[tgt]
        choice[tgt] = dict(lstm_test_macro_f1=float(s.loc["lstm", "macro_f1_mean"]),
                           transformer_test_macro_f1=float(
                               s.loc["transformer", "macro_f1_mean"]),
                           chosen=("transformer" if s.loc["transformer", "macro_f1_mean"] >
                                   s.loc["lstm", "macro_f1_mean"] else "lstm"))
    S = dict(scipy_version=scipy.__version__,
             exact_null_attainable_p_n6=sorted(set(nulls[6].values()))[:4],
             exact_null_attainable_p_n11=sorted(set(nulls[11].values()))[:4],
             selection_of_best_sequence_model=choice,
             selection_rule="significance.py: best_t = mean TEST macro-F1 over 5 seeds "
                            "(runs table built from test-set scores); best baseline "
                            "likewise, excluding persistence")
    dump_json(S, "r13_summary.json")
    pd.set_option("display.width", 250)
    print(comp.drop(columns=["block_diffs", "scipy_warnings"]).round(4).to_string())
    print(S)


if __name__ == "__main__":
    main()
