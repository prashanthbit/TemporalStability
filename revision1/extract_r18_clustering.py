"""Exact macro-F1 range of the four clustering -> SVM pipelines; whether they are
statistically distinguishable from one another (NEW: no such test existed in
significance.py); and why the mapping-robustness 'best minus persistence' maximum
(0.079) differs from the Table 4 sensing_intuitive gap.

Reads : results/table_main.csv, results/block_scores.csv,
        results/table_mapping_robustness.csv, results/mapping_robustness_by_method.csv,
        data/processed/preds/*.npy
Writes: results/revision1/details/r18_clustering_range.csv
        results/revision1/details/r18_clustering_pairwise.csv
        results/revision1/details/r18_gap_reconciliation.csv
        results/revision1/details/r18_ggg_standardisation_artefact.csv
        results/revision1/details/r18_scores_excluding_GGG.csv

Run:  cd code && .venv/bin/python revision1/extract_r18_clustering.py
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from extract_bootstrap import PairedBootstrap, load_preds
from extract_common import RESULTS_DIR, out
from dataset import load_task

CL = ["kmeans_svm", "fcm_svm", "spectral_svm", "dpc_svm"]
T3 = ["active_reflective", "sensing_intuitive", "sequential_global"]


def main():
    tm = pd.read_csv(RESULTS_DIR / "table_main.csv")
    tm = tm[(tm["mode"] == "full")]
    c = tm[tm.method.isin(CL)][["target", "method", "macro_f1_mean", "macro_f1_std"]]
    rng = pd.DataFrame([dict(scope="all three indices", min=c.macro_f1_mean.min(),
                             argmin=" ".join(c.loc[c.macro_f1_mean.idxmin(),
                                                   ["target", "method"]]),
                             max=c.macro_f1_mean.max(),
                             argmax=" ".join(c.loc[c.macro_f1_mean.idxmax(),
                                                   ["target", "method"]]))] +
                       [dict(scope=t, min=g.macro_f1_mean.min(), max=g.macro_f1_mean.max(),
                             spread=g.macro_f1_mean.max() - g.macro_f1_mean.min(),
                             persistence=float(tm[(tm.target == t) &
                                                  (tm.method == "persistence")]
                                               .macro_f1_mean.iloc[0]))
                        for t, g in c.groupby("target")])
    rng.to_csv(out("r18_clustering_range.csv"), index=False)

    bs = pd.read_csv(RESULTS_DIR / "block_scores.csv")
    rows = []
    for t in T3:
        tk = load_task(t)
        te = tk["split"] == "test"
        bt = PairedBootstrap(tk["y"][te], tk["rows"].id_student.to_numpy()[te])
        P = {m: load_preds(t, "full", m) for m in CL}
        w = (bs[(bs.target == t) & bs.method.isin(CL)].groupby(["block", "method"])
             .macro_f1.mean().unstack())
        for a, b in itertools.combinations(CL, 2):
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                st, p = wilcoxon(w[a], w[b], method="exact")
            rows.append(dict(target=t, comparison=f"{a} vs {b}", n_blocks=len(w),
                             block_mean_diff=float((w[a] - w[b]).mean()),
                             wilcoxon_p=float(p),
                             n_zero_block_diffs=int(((w[a] - w[b]).abs() < 1e-12).sum()),
                             scipy_warning="; ".join(str(x.message)[:70] for x in wl),
                             **bt.compare(a, P[a], b, P[b])))
    pw = pd.DataFrame(rows)
    pw.to_csv(out("r18_clustering_pairwise.csv"), index=False)

    # ---------------------------------------------------- 0.079 vs Table 4 gap
    mr = pd.read_csv(RESULTS_DIR / "table_mapping_robustness.csv")
    mbm = pd.read_csv(RESULTS_DIR / "mapping_robustness_by_method.csv")
    rec = []
    for t in T3:
        a = mr[(mr.label_definition == "B_ours") & (mr["index"] == t)].iloc[0]
        s = tm[tm.target == t].set_index("method").macro_f1_mean
        best_m = s[["lstm", "transformer", "xgboost", "rf", "logreg"]].idxmax()
        rec.append(dict(index=t,
                        robustness_n_test=int(a.n_test_instances),
                        robustness_seeds=int(a.n_seeds),
                        robustness_models="xgboost, lstm",
                        robustness_persistence=a.persistence_f1_full,
                        robustness_xgboost=a.xgboost_f1_full, robustness_lstm=a.lstm_f1_full,
                        robustness_best_minus_persistence=a.best_minus_persistence,
                        table4_n_test=int(tm[(tm.target == t)].iloc[0:1].shape[0] and
                                          load_task(t)["split"].tolist().count("test")),
                        table4_seeds=5, table4_best_model=best_m,
                        table4_persistence=float(s["persistence"]),
                        table4_best=float(s[best_m]),
                        table4_best_minus_persistence=float(s[best_m] - s["persistence"]),
                        table4_lstm_minus_persistence=float(s["lstm"] - s["persistence"])))
    rec = pd.DataFrame(rec)
    rec.to_csv(out("r18_gap_reconciliation.csv"), index=False)
    # ---------------------------------------------------- GGG standardisation artefact
    # dataset.standardise z-scores WITHIN module on train rows; GGG has a single 2013
    # presentation, so stat__n_weeks_grid is constant in GGG train rows but its float32
    # sd is not exactly 0 (0.974359 is not representable), so it escapes the sd<1e-6 guard
    # and the 2014 GGG rows get |z| in the hundreds.
    from dataset import standardise
    from sklearn.metrics import f1_score
    art, exg = [], []
    ALLM = ["majority", "persistence", "logreg", "rf", "xgboost"] + CL + ["lstm",
                                                                          "transformer"]
    for t in T3:
        raw = load_task(t)
        tk = standardise(load_task(t))
        te = tk["split"] == "test"
        r = tk["rows"][te]
        blk = (r.code_module + "-" + r.code_presentation).to_numpy()
        j = tk["tab_names"].index("stat__n_weeks_grid")
        y = tk["y"][te]
        for b in np.unique(blk):
            m = blk == b
            row = dict(index=t, block=b, n=int(m.sum()),
                       max_abs_z_any_feature=float(np.abs(tk["Xt"][te][m]).max()),
                       z_n_weeks_grid=float(np.unique(tk["Xt"][te][m, j])[0]),
                       true_class_counts=str(np.bincount(y[m], minlength=3).tolist()))
            for meth in ["logreg"] + CL + ["xgboost"]:
                P = load_preds(t, "full", meth)
                cnts = np.mean([np.bincount(p[m], minlength=3) for p in P.values()], 0)
                row[f"pred_counts_{meth}"] = str(np.round(cnts).astype(int).tolist())
            art.append(row)
        g = np.array([b.startswith("GGG") for b in blk])
        for meth in ALLM:
            P = load_preds(t, "full", meth)
            f_all = np.mean([f1_score(y, p, average="macro") for p in P.values()])
            f_ex = np.mean([f1_score(y[~g], p[~g], average="macro") for p in P.values()])
            exg.append(dict(index=t, method=meth, macro_f1_all=f_all,
                            macro_f1_excluding_GGG=f_ex, n_all=len(y),
                            n_excluding_GGG=int((~g).sum())))
    art = pd.DataFrame(art)
    art.to_csv(out("r18_ggg_standardisation_artefact.csv"), index=False)
    exg = pd.DataFrame(exg)
    exg.to_csv(out("r18_scores_excluding_GGG.csv"), index=False)

    pd.set_option("display.width", 250)
    print(art[art.block.str.startswith("GGG")].to_string(index=False))
    print(exg.round(4).to_string(index=False))
    print(rng.to_string(index=False))
    print(pw.round(4).to_string(index=False))
    print(rec.round(4).T.to_string())
    print("max best_minus_persistence over 10 robustness indices:",
          mr.best_minus_persistence.max())


if __name__ == "__main__":
    main()
