"""Canonical revision-1 analysis: Table 4, per-block scores, persistence-defined subset,
validation-based model selection, significance (exact block Wilcoxon + learner-clustered
bootstrap, Holm), family ablations vs persistence.

Reads : results/revision1/canonical/runs/model_runs_*.csv   (canon_tabular / canon_temporal)
        data/processed/revision1/preds/*.npy                  (canonical test/val predictions)
Writes: results/revision1/canonical/
          table4_main.csv/.md/.tex            mean, sd over 5 seeds (full inputs)
          per_class_pooled.csv                per-class precision/recall/F1, seed-averaged
          block_scores_long.csv               macro-F1 per module x presentation x seed
          block_scores_seed_avg.csv           seed-averaged, wide (the paired block table)
          persistence_subset.csv              scores on test rows where persistence is defined
          model_selection_val.csv             best sequence / non-sequence model on VALIDATION
          tests_vs_persistence.csv            every model vs persistence, Holm over all
          tests_seq_vs_nonseq.csv             selected sequence vs selected non-sequence
          ablation_table.csv/.md              family / family_strict vs full, bootstrap vs persistence
          ablation_excluded_columns.json
          analysis_summary.json

Run:  .venv/bin/python revision1/canon_analyse.py
"""
import json
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, precision_recall_fscore_support

import canon_common as C
from dataset import _excluded_columns
from extract_bootstrap import PairedBootstrap

OUT = C.CANON
TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]
ORDER = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm", "fcm_svm",
         "spectral_svm", "dpc_svm", "lstm", "transformer"]
SEQ = ["lstm", "transformer"]
NONSEQ = ["logreg", "rf", "xgboost", "kmeans_svm", "fcm_svm", "spectral_svm", "dpc_svm"]
LABEL = {"majority": "Majority class", "persistence": "Persistence (copy week t)",
         "logreg": "Logistic regression", "rf": "Random forest",
         "xgboost": "Gradient boosting (XGBoost)", "kmeans_svm": "K-Means -> SVM",
         "fcm_svm": "Fuzzy C-Means -> SVM", "spectral_svm": "Spectral -> SVM",
         "dpc_svm": "Density peaks -> SVM", "lstm": "LSTM", "transformer": "Transformer"}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def wilcox(a, b):
    d = np.asarray(a) - np.asarray(b)
    nz = int((np.abs(d) < 1e-12).sum())
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        st, p = wilcoxon(a, b, zero_method="wilcox", method="exact")
    msg = "; ".join(str(x.message)[:90] for x in wl)
    method = "normal approximation (scipy switched: zeros present)" if nz else "exact"
    return float(st), float(p), nz, method, msg


def test_frame(target, mode="full"):
    task = C.load_task(target, mode=mode)
    te = task["split"] == "test"
    r = task["rows"][te].reset_index(drop=True)
    return dict(y=task["y"][te], persist_def=~np.isnan(task["persist"][te]),
                blocks=(r.code_module.astype(str) + "-" + r.code_presentation.astype(str))
                .to_numpy(), learners=r.id_student.to_numpy())


def table4(runs):
    g = runs.groupby(["target", "mode", "method"])
    t = g.agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
              balanced_acc_mean=("balanced_acc", "mean"),
              balanced_acc_sd=("balanced_acc", "std"),
              kappa_mean=("kappa", "mean"), kappa_sd=("kappa", "std"),
              accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
              val_macro_f1_mean=("val_macro_f1", "mean"),
              val_macro_f1_sd=("val_macro_f1", "std"),
              fit_seconds_mean=("fit_seconds", "mean"), n_seeds=("seed", "nunique"),
              n_train=("n_train", "first"), n_val=("n_val", "first"),
              n_test=("n_test", "first")).reset_index()
    t["_o"] = t.method.map({m: i for i, m in enumerate(ORDER)})
    t["_t"] = t.target.map({m: i for i, m in enumerate(TARGETS)})
    return t.sort_values(["mode", "_t", "_o"]).drop(columns=["_o", "_t"])


TO = "$\\to$"


def write_table4(t):
    f = t[t["mode"] == "full"]
    f.to_csv(OUT / "table4_main.csv", index=False)
    fm = lambda m, s: f"{m:.3f} ± {s:.3f}"
    lines = ["# Table 4 (canonical): test = 2014, mean ± sd over 5 seeds\n",
             "| Index | Method | Macro-F1 | Balanced acc. | Kappa | Accuracy | Val macro-F1 |",
             "|---|---|---|---|---|---|---|"]
    tex = []
    for r in f.itertuples():
        sd = lambda x: 0.0 if np.isnan(x) else x
        lines.append(f"| {r.target} | {LABEL[r.method]} | {fm(r.macro_f1_mean, sd(r.macro_f1_sd))}"
                     f" | {fm(r.balanced_acc_mean, sd(r.balanced_acc_sd))} | "
                     f"{fm(r.kappa_mean, sd(r.kappa_sd))} | "
                     f"{fm(r.accuracy_mean, sd(r.accuracy_sd))} | "
                     f"{fm(r.val_macro_f1_mean, sd(r.val_macro_f1_sd))} |")
        nm = LABEL[r.method].replace("->", TO)
        tex.append(f"{r.target.replace('_', '--')} & {nm} & "
                   f"{r.macro_f1_mean:.3f} $\\pm$ {sd(r.macro_f1_sd):.3f} & "
                   f"{r.balanced_acc_mean:.3f} $\\pm$ {sd(r.balanced_acc_sd):.3f} & "
                   f"{r.kappa_mean:.3f} $\\pm$ {sd(r.kappa_sd):.3f} & "
                   f"{r.accuracy_mean:.3f} $\\pm$ {sd(r.accuracy_sd):.3f} \\\\")
    (OUT / "table4_main.md").write_text("\n".join(lines) + "\n")
    (OUT / "table4_main.tex").write_text("\n".join(tex) + "\n")


def dump_std_log():
    out = {}
    for tgt in TARGETS:
        out[tgt] = C.standardise(C.load_task(tgt))["std_log"]
    with open(OUT / "std_log.json", "w") as f:
        json.dump(out, f, indent=1)


def main():
    if not (OUT / "std_log.json").exists():
        dump_std_log()
    runs = C.load_runs()
    t = table4(runs)
    write_table4(t)
    summ = dict(scipy_version=scipy.__version__, n_boot=2000, bootstrap_seed=C.SEED,
                wilcoxon=("scipy.stats.wilcoxon(zero_method='wilcox' [zero differences "
                          "dropped], method='exact'); two-sided; seed-averaged block "
                          "macro-F1; if a zero difference occurs scipy falls back to the "
                          "normal approximation and this is flagged per row"))
    long_rows, pc_rows, sub_rows, sel_rows, vs_p, seqns = [], [], [], [], [], []
    for tgt in TARGETS:
        tf = test_frame(tgt)
        y, blocks = tf["y"], tf["blocks"]
        meths = [m for m in ORDER if len(C.load_preds(tgt, "full", m))]
        P = {m: C.load_preds(tgt, "full", m) for m in meths}
        ub = np.unique(blocks)
        for m in meths:
            for s, p in P[m].items():
                for b in ub:
                    k = blocks == b
                    long_rows.append(dict(target=tgt, method=m, seed=s, block=b,
                                          n=int(k.sum()),
                                          macro_f1=f1_score(y[k], p[k], average="macro",
                                                            zero_division=0)))
            pr, rc, f1, sup = np.mean([precision_recall_fscore_support(
                y, p, labels=[0, 1, 2], zero_division=0) for p in P[m].values()], axis=0)
            for c in range(3):
                pc_rows.append(dict(target=tgt, method=m, cls=c, precision=pr[c],
                                    recall=rc[c], f1=f1[c], support=int(sup[c]),
                                    test_share=float((y == c).mean())))
            d = tf["persist_def"]
            sub_rows.append(dict(target=tgt, method=m, subset="persistence_defined",
                                 n=int(d.sum()), share_of_test=float(d.mean()),
                                 macro_f1=np.mean([f1_score(y[d], p[d], average="macro",
                                                            zero_division=0)
                                                   for p in P[m].values()]),
                                 macro_f1_complement=np.mean([f1_score(
                                     y[~d], p[~d], average="macro", zero_division=0)
                                     for p in P[m].values()])))
        lb = pd.DataFrame([r for r in long_rows if r["target"] == tgt])
        avg = lb.groupby(["method", "block"]).macro_f1.mean().unstack(0)
        # validation-based selection
        tv = t[(t.target == tgt) & (t["mode"] == "full")].set_index("method")
        s_seq = tv.loc[[m for m in SEQ if m in tv.index], "val_macro_f1_mean"].idxmax()
        s_ns = tv.loc[[m for m in NONSEQ if m in tv.index], "val_macro_f1_mean"].idxmax()
        for kind, m in (("sequence", s_seq), ("non_sequence", s_ns)):
            sel_rows.append(dict(target=tgt, kind=kind, selected=m,
                                 val_macro_f1_mean=tv.loc[m, "val_macro_f1_mean"],
                                 test_macro_f1_mean=tv.loc[m, "macro_f1_mean"],
                                 candidates=";".join(
                                     f"{c}:{tv.loc[c, 'val_macro_f1_mean']:.4f}"
                                     for c in (SEQ if kind == "sequence" else NONSEQ)
                                     if c in tv.index)))
        bt = PairedBootstrap(y, tf["learners"], seed=C.SEED)

        def compare(a, b):
            st, p, nz, meth, msg = wilcox(avg[a].to_numpy(), avg[b].to_numpy())
            d = (avg[a] - avg[b]).to_numpy()
            bs = bt.compare(a, P[a], b, P[b])
            dist = bt.dist(a, P[a]) - bt.dist(b, P[b])
            p_boot = float(min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean())))
            return dict(target=tgt, model_a=a, model_b=b, n_blocks=len(d),
                        n_blocks_a_better=int((d > 0).sum()),
                        block_weighted_mean_diff=float(d.mean()),
                        block_median_diff=float(np.median(d)),
                        pooled_diff=float(tv.loc[a, "macro_f1_mean"] -
                                          tv.loc[b, "macro_f1_mean"]),
                        wilcoxon_W=st, wilcoxon_p=p, n_zero_diffs=nz,
                        wilcoxon_method=meth, scipy_warning=msg,
                        boot_mean_diff=bs["boot_mean_diff"], boot_ci_low=bs["ci_low"],
                        boot_ci_high=bs["ci_high"], boot_p_two_sided=p_boot,
                        n_learners=bs["n_learners"])
        for m in meths:
            if m not in ("persistence", "majority"):
                vs_p.append(compare(m, "persistence"))
        seqns.append(dict(compare(s_seq, s_ns), selection="validation macro-F1"))
        print(tgt, "selected", s_seq, s_ns, flush=True)
    pd.DataFrame(long_rows).to_csv(OUT / "block_scores_long.csv", index=False)
    lb = pd.DataFrame(long_rows)
    (lb.groupby(["target", "block", "method"]).macro_f1.mean().unstack("method")
       .reindex(columns=[m for m in ORDER if m in lb.method.unique()])
       .reset_index().to_csv(OUT / "block_scores_seed_avg.csv", index=False))
    pd.DataFrame(pc_rows).to_csv(OUT / "per_class_pooled.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(OUT / "persistence_subset.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "model_selection_val.csv", index=False)
    vp = pd.DataFrame(vs_p)
    vp["wilcoxon_p_holm_all"] = holm(vp.wilcoxon_p)
    vp["boot_p_holm_all"] = holm(vp.boot_p_two_sided)
    vp.to_csv(OUT / "tests_vs_persistence.csv", index=False)
    sn = pd.DataFrame(seqns)
    sn["wilcoxon_p_holm_4targets"] = holm(sn.wilcoxon_p)
    sn["boot_p_holm_4targets"] = holm(sn.boot_p_two_sided)
    sn.to_csv(OUT / "tests_seq_vs_nonseq.csv", index=False)
    summ["holm_family_vs_persistence"] = (f"{len(vp)} comparisons: every model except "
                                          "majority vs persistence, all 4 indices")
    summ["holm_family_seq_vs_nonseq"] = "4 comparisons (one per index)"

    # ------------------------------------------------------------------ ablations
    abl, excl = [], {}
    for tgt in TARGETS[:3]:
        tf = test_frame(tgt)
        bt = PairedBootstrap(tf["y"], tf["learners"], seed=C.SEED)
        Pp = C.load_preds(tgt, "full", "persistence")
        for mode in ("full", "family", "family_strict"):
            if mode != "full":
                excl[f"{tgt}|{mode}"] = sorted(_excluded_columns(tgt, mode))
            for m in ("logreg", "xgboost", "lstm"):
                P = C.load_preds(tgt, mode, m)
                if not P:
                    continue
                tr = t[(t.target == tgt) & (t["mode"] == mode) & (t.method == m)].iloc[0]
                bs = bt.compare(f"{mode}{m}", P, "persistence", Pp)
                abl.append(dict(target=tgt, mode=mode, method=m,
                                macro_f1_mean=tr.macro_f1_mean, macro_f1_sd=tr.macro_f1_sd,
                                n_seeds=tr.n_seeds, n_features_note="see excluded columns",
                                diff_vs_persistence=bs["boot_mean_diff"],
                                ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                                share_opposite_sign=bs["share_opposite_sign"]))
    ab = pd.DataFrame(abl)
    ab.to_csv(OUT / "ablation_table.csv", index=False)
    with open(OUT / "ablation_table.md", "w") as f:
        f.write("# Family ablations (canonical), macro-F1 mean ± sd over 5 seeds; "
                "difference vs persistence = learner-clustered bootstrap (2000), 95% CI\n\n")
        f.write(ab.round(4).to_markdown(index=False))
    with open(OUT / "ablation_excluded_columns.json", "w") as f:
        json.dump(excl, f, indent=1)
    t.to_csv(OUT / "table_all_modes.csv", index=False)
    with open(OUT / "analysis_summary.json", "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    main()
