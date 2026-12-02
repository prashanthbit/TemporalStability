"""Stage 4: aggregate all runs into the paper's tables, figures and significance tests.

Inputs  : code/results/model_runs.csv, code/results/per_presentation_scores.csv,
          data/processed/preds/*.npy
Outputs : code/results/table_main.csv / table_main.md, table_ablation_family.csv,
          significance_tests.csv, sensing_module_diagnostics.csv,
          fig_macro_f1_by_target.png, aggregate_summary.json

Run:  python aggregate.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon

from config import PROC_DIR, RESULTS_DIR
from dataset import TARGETS, load_task
from harness import PRED_DIR, PRES_CSV, RUNS_CSV

METHOD_ORDER = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm",
                "fcm_svm", "spectral_svm", "dpc_svm", "lstm", "transformer"]
TEMPORAL = ["lstm", "transformer"]
BASELINES = [m for m in METHOD_ORDER if m not in TEMPORAL]


def load_runs():
    shards = sorted(RESULTS_DIR.glob("model_runs*.csv"))
    df = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)
    df = df[~df.method.str.endswith("_smoke")]
    df = df.drop_duplicates(["target", "mode", "method", "seed"], keep="last")
    return df


def main():
    runs = load_runs()
    S = {"n_runs": int(len(runs)),
         "seeds_per_cell": int(runs.groupby(["target", "mode", "method"]).seed.nunique().min())}

    agg = (runs.groupby(["target", "mode", "method"])
           .agg(n_seeds=("seed", "nunique"),
                macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                bacc_mean=("balanced_acc", "mean"), bacc_std=("balanced_acc", "std"),
                kappa_mean=("kappa", "mean"), kappa_std=("kappa", "std"),
                acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                fit_seconds_mean=("fit_seconds", "mean")).reset_index())
    agg["method_rank"] = agg.method.map({m: i for i, m in enumerate(METHOD_ORDER)})
    agg = agg.sort_values(["mode", "target", "method_rank"]).drop(columns="method_rank")
    agg.to_csv(RESULTS_DIR / "table_main.csv", index=False)

    def fmt(df):
        out = df.copy()
        for m in ["macro_f1", "bacc", "kappa", "acc"]:
            out[m] = (out[f"{m}_mean"].map("{:.3f}".format) + " ± " +
                      out[f"{m}_std"].fillna(0).map("{:.3f}".format))
        return out[["target", "method", "n_seeds", "macro_f1", "bacc", "kappa", "acc"]]

    lines = ["# Main results (mean ± std over seeds, test = 2014 presentations)", ""]
    for tgt in agg[agg["mode"] == "full"].target.unique():
        lines += [f"## {tgt}", "",
                  fmt(agg[(agg["mode"] == "full") & (agg.target == tgt)]).to_markdown(
                      index=False), ""]
    abl = agg[agg["mode"].isin(["family", "family_strict"])]
    if len(abl):
        abl.to_csv(RESULTS_DIR / "table_ablation_family.csv", index=False)
        a2 = abl.copy()
        a2["target"] = a2["mode"] + " | " + a2["target"]
        lines += ["# Feature-family separation ablations", "",
                  fmt(a2).to_markdown(index=False), ""]
    (RESULTS_DIR / "table_main.md").write_text("\n".join(lines))

    # ------------------------------------------------------------- significance tests
    # Paired blocks = module x presentation of the 2014 test set (11 blocks) x seed.
    # Block scores are recomputed from the saved prediction files, because the
    # per_presentation_scores.csv written during the runs keyed blocks on the
    # presentation code alone (2014B / 2014J) and so had only 2 blocks.
    from sklearn.metrics import f1_score
    tests, block_rows = [], []
    for tgt in agg[agg["mode"] == "full"].target.unique():
        tk = load_task(tgt)
        te = tk["split"] == "test"
        y = tk["y"][te]
        blocks = (tk["rows"].code_module + "-" + tk["rows"].code_presentation).to_numpy()[te]
        uniq = np.unique(blocks)

        def block_scores(method):
            out = {}
            for seed in sorted(runs[(runs.target == tgt) & (runs["mode"] == "full") &
                                    (runs.method == method)].seed.unique()):
                f = PRED_DIR / f"{tgt}__full__{method}__{seed}.npy"
                if not f.exists():
                    continue
                p = np.load(f)
                for b in uniq:
                    m = blocks == b
                    out[(b, seed)] = f1_score(y[m], p[m], average="macro", zero_division=0)
            return out

        sub = agg[(agg["mode"] == "full") & (agg.target == tgt)]
        scores = {m: block_scores(m) for m in sub.method}
        for m, sc in scores.items():
            for (b, seed), v in sc.items():
                block_rows.append(dict(target=tgt, method=m, block=b, seed=seed,
                                       macro_f1=v))
        av_t = [m for m in TEMPORAL if m in scores and scores[m]]
        av_b = [m for m in BASELINES if m in scores and scores[m]]
        if not av_t or not av_b:
            continue
        best_t = sub[sub.method.isin(av_t)].sort_values("macro_f1_mean").iloc[-1].method
        best_b = sub[sub.method.isin(av_b)].sort_values("macro_f1_mean").iloc[-1].method
        for ref in dict.fromkeys([best_b, "persistence"]):
            if ref not in scores or not scores[ref]:
                continue
            common = sorted(set(scores[best_t]) & set(scores[ref]))
            if len(common) >= 6:
                a = np.array([scores[best_t][k] for k in common])
                b = np.array([scores[ref][k] for k in common])
                st, pv = wilcoxon(a, b)
                tests.append(dict(target=tgt, comparison=f"{best_t} vs {ref}",
                                  test="wilcoxon_block_x_seed", n_pairs=len(common),
                                  statistic=float(st), p_value=float(pv),
                                  mean_diff_macro_f1=float((a - b).mean())))
            sa = runs[(runs.target == tgt) & (runs["mode"] == "full") &
                      (runs.method == best_t)].set_index("seed").macro_f1.sort_index()
            sb = runs[(runs.target == tgt) & (runs["mode"] == "full") &
                      (runs.method == ref)].set_index("seed").macro_f1.sort_index()
            ci = sa.index.intersection(sb.index)
            if len(ci) >= 5:
                st2, p2 = wilcoxon(sa.loc[ci], sb.loc[ci])
                tests.append(dict(target=tgt, comparison=f"{best_t} vs {ref}",
                                  test="wilcoxon_seeds", n_pairs=len(ci),
                                  statistic=float(st2), p_value=float(p2),
                                  mean_diff_macro_f1=float((sa.loc[ci] - sb.loc[ci]).mean())))
            t = tests_mcnemar(tgt, best_t, ref)
            if t:
                tests.append(t)
    pd.DataFrame(block_rows).to_csv(RESULTS_DIR / "block_scores.csv", index=False)
    # The block x seed Wilcoxon is pseudo-replication (11 blocks repeated over 5 seeds).
    # It is written to its own file and marked superseded; significance.py owns
    # significance_tests.csv and computes the tests the paper should quote.
    pd.DataFrame(tests).to_csv(
        RESULTS_DIR / "significance_tests_superseded_blockxseed.csv", index=False)

    # sensing_intuitive module evidence now lives in sensing_module_evidence.py: the
    # canonical target excludes AAA/BBB/EEE by construction, so the diagnostic cannot be
    # computed from the task any more.

    # ------------------------------------------------------------------------ figure
    full = agg[agg["mode"] == "full"]
    tg = list(full.target.unique())
    meths = [m for m in METHOD_ORDER if m in set(full.method)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    wdt = 0.8 / len(meths)
    for i, m in enumerate(meths):
        v = [full[(full.target == t) & (full.method == m)].macro_f1_mean.mean() for t in tg]
        e = [full[(full.target == t) & (full.method == m)].macro_f1_std.mean() for t in tg]
        ax.bar(np.arange(len(tg)) + i * wdt, v, wdt, yerr=e, capsize=2, label=m)
    ax.set_xticks(np.arange(len(tg)) + 0.4); ax.set_xticklabels(tg, rotation=12)
    ax.set_ylabel("macro-F1 (test = 2014)"); ax.legend(ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fig_macro_f1_by_target.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "aggregate_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)
    print(fmt(full).to_string(index=False))
    if tests:
        print()
        print(pd.DataFrame(tests).to_string(index=False))


def tests_mcnemar(target, a, b, seed=None):
    from harness import SEEDS
    seed = seed or SEEDS[0]
    fa = PRED_DIR / f"{target}__full__{a}__{seed}.npy"
    fb = PRED_DIR / f"{target}__full__{b}__{seed}.npy"
    if not (fa.exists() and fb.exists()):
        return None
    tk = load_task(target)
    y = tk["y"][tk["split"] == "test"]
    pa, pb = np.load(fa), np.load(fb)
    ca, cb = pa == y, pb == y
    n01 = int((~ca & cb).sum()); n10 = int((ca & ~cb).sum())
    if n01 + n10 == 0:
        return None
    stat = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(target=target, comparison=f"{a} vs {b}", test=f"mcnemar_seed{seed}",
                n_pairs=n01 + n10, statistic=float(stat),
                p_value=float(1 - chi2.cdf(stat, 1)),
                mean_diff_macro_f1=np.nan, n_only_a_correct=n10, n_only_b_correct=n01)


if __name__ == "__main__":
    main()
