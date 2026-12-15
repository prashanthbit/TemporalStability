"""Full Table 4 (macro-F1, balanced accuracy, kappa, accuracy; mean +- sd over 5
seeds) for every method x index, per-class support/recall/confusion for visual_verbal
(majority, XGBoost, LSTM), the module-AAA sensing_intuitive evidence, and the scores of
every method on the instances where persistence is defined vs where it falls back.

Reads : results/table_main.csv, data/processed/preds/*.npy, model_instances.parquet,
        code/results_backup_pre_canonical/block_scores.csv (archived pre-canonical runs)
Writes: results/revision1/details/r17_table4_full.csv
        results/revision1/details/r17_visual_verbal_per_class.csv
        results/revision1/details/r17_visual_verbal_confusions.csv
        results/revision1/details/r17_sensing_AAA.csv
        results/revision1/details/r17_persistence_defined_subsets.csv

Run:  cd code && .venv/bin/python revision1/extract_r17_metrics.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from extract_common import CODE, PRED_DIR, PROC_DIR, RESULTS_DIR, out
from dataset import load_task
from harness import SEEDS

ORDER = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm", "fcm_svm",
         "spectral_svm", "dpc_svm", "lstm", "transformer"]
TARGETS = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]


def preds(tgt, m, mode="full"):
    return {s: np.load(PRED_DIR / f"{tgt}__{mode}__{m}__{s}.npy") for s in SEEDS
            if (PRED_DIR / f"{tgt}__{mode}__{m}__{s}.npy").exists()}


def main():
    tm = pd.read_csv(RESULTS_DIR / "table_main.csv")
    tm = tm[tm["mode"] == "full"].copy()
    tm["_o"] = tm.method.map({m: i for i, m in enumerate(ORDER)})
    tm = tm.sort_values(["target", "_o"]).drop(columns="_o")
    t4 = tm[["target", "method", "n_seeds"]].copy()
    for k, lab in [("macro_f1", "macro_f1"), ("bacc", "balanced_acc"), ("kappa", "kappa"),
                   ("acc", "accuracy")]:
        t4[lab] = tm[f"{k}_mean"].map("{:.3f}".format) + " ± " + \
            tm[f"{k}_std"].fillna(0).map("{:.3f}".format)
    t4.to_csv(out("r17_table4_full.csv"), index=False)

    # ---------------------------------------------------- visual_verbal per class
    tk = load_task("visual_verbal")
    te = tk["split"] == "test"
    y = tk["y"][te]
    pc, conf = [], []
    for m in ["majority", "persistence", "xgboost", "lstm"]:
        P = preds("visual_verbal", m)
        for c in range(3):
            rec = [((p == c) & (y == c)).sum() / max((y == c).sum(), 1) for p in P.values()]
            prec = [((p == c) & (y == c)).sum() / max((p == c).sum(), 1) for p in P.values()]
            npred = [int((p == c).sum()) for p in P.values()]
            pc.append(dict(method=m, cls=c, support=int((y == c).sum()),
                           recall_mean=float(np.mean(rec)), recall_sd=float(np.std(rec, ddof=1))
                           if len(rec) > 1 else 0.0,
                           precision_mean=float(np.mean(prec)),
                           n_predicted_mean=float(np.mean(npred))))
        for s, p in P.items():
            M = confusion_matrix(y, p, labels=[0, 1, 2])
            conf.append(dict(method=m, seed=s, **{f"true{a}_pred{b}": int(M[a, b])
                                                  for a in range(3) for b in range(3)},
                             accuracy=float((y == p).mean()),
                             macro_f1=float(f1_score(y, p, average="macro",
                                                     zero_division=0))))
    pd.DataFrame(pc).to_csv(out("r17_visual_verbal_per_class.csv"), index=False)
    pd.DataFrame(conf).to_csv(out("r17_visual_verbal_confusions.csv"), index=False)

    # ---------------------------------------------------- sensing AAA
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    aaa = r[(r.code_module == "AAA") & r.y_sensing_intuitive.notna()]
    rows = [dict(item="AAA instances with a defined week-t+1 sensing index", split=s,
                 n=int((aaa.split == s).sum()),
                 share_index_exactly_minus1=float((aaa[aaa.split == s]
                                                   .y_sensing_intuitive == -1).mean()))
            for s in ["train", "val", "test"]]
    aaa_rows = pd.DataFrame(rows)
    bk = CODE / "results_backup_pre_canonical" / "block_scores.csv"
    if bk.exists():
        b = pd.read_csv(bk)
        b = b[(b.target == "sensing_intuitive") & (b.block == "AAA-2014J")]
        bb = b.groupby("method").macro_f1.agg(["mean", "min", "max", "count"]).reset_index()
        bb.insert(0, "item", "archived pre-canonical block macro-F1 on AAA-2014J "
                             "(results_backup_pre_canonical/block_scores.csv)")
        aaa_rows = pd.concat([aaa_rows, bb], ignore_index=True)
    aaa_rows.to_csv(out("r17_sensing_AAA.csv"), index=False)

    # ---------------------------------------------------- persistence defined subsets
    sub = []
    for tgt in ["active_reflective", "sensing_intuitive", "sequential_global"]:
        tk = load_task(tgt)
        te = tk["split"] == "test"
        y = tk["y"][te]
        defined = ~np.isnan(tk["persist"][te])
        for m in ["persistence", "xgboost", "lstm", "transformer", "majority"]:
            P = preds(tgt, m)
            for nm, mask in [("week_t_defined", defined), ("week_t_undefined", ~defined),
                             ("all", np.ones_like(defined))]:
                f = [f1_score(y[mask], p[mask], average="macro", zero_division=0)
                     for p in P.values()]
                sub.append(dict(target=tgt, method=m, subset=nm, n=int(mask.sum()),
                                macro_f1_mean=float(np.mean(f)),
                                macro_f1_sd=float(np.std(f, ddof=1)) if len(f) > 1 else 0.0))
    sub = pd.DataFrame(sub)
    sub.to_csv(out("r17_persistence_defined_subsets.csv"), index=False)

    pd.set_option("display.width", 250)
    print(t4.to_string(index=False))
    print(pd.DataFrame(pc).round(4).to_string(index=False))
    print(pd.DataFrame(conf).groupby("method").mean(numeric_only=True).round(1).T)
    print(aaa_rows.to_string(index=False))
    print(sub.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
