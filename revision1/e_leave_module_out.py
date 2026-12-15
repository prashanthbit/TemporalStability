"""Analysis E: leave-module-out check on OULAD.

For each index and each module m in its scope (six modules; sensing_intuitive: DDD, FFF,
GGG only), train on the 2013 rows of the OTHER modules (paper train split; early stopping
on the paper's 2013 validation learners of the other modules) and test on module m's 2014
rows (paper test split). Labels, cut points, features and XGBoost settings are the main
protocol's (load_task(target, "full")). Note: the label cut points were fitted on 2013
training rows of all in-scope modules, so the held-out module's 2013 rows informed the cut
points (never its 2014 rows). The held-out module has no training rows, so its features
are z-scored with pooled training statistics (dataset.standardise falls back the same way).

Comparators on the same test rows: majority (training-module majority), persistence
(majority where week t is undefined), and - for context - the paper's in-module XGBoost and
LSTM (saved predictions, 5 seeds, trained WITH module m's 2013 data).

Feature fixes (version 1.1.0): delta__week_norm dropped; z-scoring in float64
with training-constant columns zeroed. The paper's saved in-module predictions used the
ORIGINAL (unfixed) features; they are labelled *_paper_in_module.

Run:  .venv/bin/python revision1/e_leave_module_out.py     (about 20 min on 10 cores)
Out:  results/revision1/E_leave_module_out_runs.csv, E_leave_module_out_summary.csv
"""
import numpy as np
import pandas as pd

from common import (INDICES3, OUT, PRED_DIR, SEEDS, SEEDS3, all_metrics, fix_task,
                    standardise_with, xgb_fit_predict)
from dataset import TARGET_MODULES, load_task, MODULES


def main():
    runs = []
    for target in INDICES3:
        tk = fix_task(load_task(target, mode="full"))
        rows, y, s = tk["rows"], tk["y"], tk["split"]
        mod = rows.code_module.to_numpy()
        te_all = s == "test"
        saved = {m: {sd: np.load(PRED_DIR / f"{target}__full__{m}__{sd}.npy") for sd in SEEDS}
                 for m in ["xgboost", "lstm"]}
        for hold in TARGET_MODULES.get(target, MODULES):
            tr = (s == "train") & (mod != hold)
            va = (s == "val") & (mod != hold)
            te = te_all & (mod == hold)
            X = standardise_with(tk, tr)
            maj = np.bincount(y[tr], minlength=3).argmax()
            base = dict(target=target, held_out_module=hold, n_train=int(tr.sum()),
                        n_test=int(te.sum()),
                        test_class_shares=np.round(np.bincount(y[te], minlength=3) / te.sum(), 4).tolist())
            runs.append(dict(base, method="majority", seed=0,
                             **all_metrics(y[te], np.full(te.sum(), maj))))
            pr = tk["persist"][te]
            runs.append(dict(base, method="persistence", seed=0,
                             persistence_undefined_share=float(np.isnan(pr).mean()),
                             **all_metrics(y[te], np.where(np.isnan(pr), maj, pr).astype(int))))
            sel = te[te_all]          # module m within the saved (full-test) predictions
            for m, pp in saved.items():
                for sd, p in pp.items():
                    runs.append(dict(base, method=f"{m}_paper_in_module", seed=sd,
                                     **all_metrics(y[te], p[sel])))
            for sd in SEEDS3:
                p, it = xgb_fit_predict(X[tr], y[tr], X[va], y[va], X[te], sd)
                runs.append(dict(base, method="xgboost_leave_module_out", seed=sd,
                                 best_iteration=it, **all_metrics(y[te], p)))
                print(f"{target} hold={hold} seed={sd} it={it} "
                      f"macroF1={runs[-1]['macro_f1']:.4f}", flush=True)
            pd.DataFrame(runs).to_csv(OUT / "E_leave_module_out_runs.csv", index=False)
    df = pd.DataFrame(runs)
    df.to_csv(OUT / "E_leave_module_out_runs.csv", index=False)
    met = ["macro_f1", "balanced_acc", "kappa", "accuracy"]
    g = df.groupby(["target", "held_out_module", "method"])
    summ = g[met].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.join(g.size().rename("n_seeds")).join(g.n_test.first()).reset_index()
    summ.to_csv(OUT / "E_leave_module_out_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.pivot_table(index=["target", "held_out_module"], columns="method",
                           values="macro_f1_mean").round(4).to_string())


if __name__ == "__main__":
    main()
