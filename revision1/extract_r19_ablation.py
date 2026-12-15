"""Feature-family ablations. For each ablation value quoted in the paper: the model,
the exact excluded input columns, the retraining, the evaluation rows (same as main?) and
the paired difference vs persistence and vs the full-feature model, with the
learner-clustered bootstrap CI computed from the saved predictions.

Reads : results/table_ablation_family.csv, results/model_runs*.csv,
        data/processed/preds/*.npy, model_weekly_features.npz
Writes: results/revision1/details/r19_excluded_columns.csv
        results/revision1/details/r19_ablation_bootstrap.csv

Run:  cd code && .venv/bin/python revision1/extract_r19_ablation.py
"""
import numpy as np
import pandas as pd

from extract_bootstrap import PairedBootstrap, load_preds
from extract_common import PROC_DIR, RESULTS_DIR, out
from dataset import _excluded_columns, load_task

T3 = ["active_reflective", "sensing_intuitive", "sequential_global"]


def main():
    z = np.load(PROC_DIR / "model_weekly_features.npz", allow_pickle=True)
    names = list(z["week_features"])
    ex = []
    for t in T3:
        for mode in ["family", "family_strict"]:
            e = sorted(_excluded_columns(t, mode))
            ex.append(dict(index=t, mode=mode, n_weekly_features_total=len(names),
                           n_weekly_features_excluded=len(e),
                           n_weekly_features_kept=len(names) - len(e),
                           n_tabular_columns_kept=4 * (len(names) - len(e)) + 49 + 1,
                           excluded_weekly_columns=" ".join(e),
                           note="each excluded weekly column is removed in all four "
                                "tabular views (last, mean8, delta, cummean) and from the "
                                "sequence tensor; the 49 static covariates and t_norm are "
                                "kept"))
    ex = pd.DataFrame(ex)
    ex.to_csv(out("r19_excluded_columns.csv"), index=False)

    runs = pd.concat([pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("model_runs*.csv"))])
    runs = runs[~runs.method.str.endswith("_smoke")].drop_duplicates(
        ["target", "mode", "method", "seed"], keep="last")
    rows = []
    for t in T3:
        tk = load_task(t)
        te = tk["split"] == "test"
        bt = PairedBootstrap(tk["y"][te], tk["rows"].id_student.to_numpy()[te])
        pers = load_preds(t, "full", "persistence")
        for mode, meths in [("family", ["logreg", "xgboost", "lstm"]),
                            ("family_strict", ["logreg", "xgboost", "lstm"])]:
            for m in meths:
                P = load_preds(t, mode, m)
                if not P:
                    continue
                n_test = runs[(runs.target == t) & (runs["mode"] == mode) &
                              (runs.method == m)].n_test.unique().tolist()
                full = load_preds(t, "full", m)
                rows.append(dict(index=t, mode=mode, method=m, n_seeds=len(P),
                                 n_test_in_runs=str(n_test),
                                 same_rows_as_main=n_test == [int(te.sum())],
                                 comparison="vs persistence (full-mode predictions)",
                                 **bt.compare((mode, m), P, ("full", "persistence"), pers)))
                rows.append(dict(index=t, mode=mode, method=m, n_seeds=len(P),
                                 n_test_in_runs=str(n_test),
                                 same_rows_as_main=n_test == [int(te.sum())],
                                 comparison=f"vs same model, full features",
                                 **bt.compare((mode, m), P, ("full", m), full)))
    bs = pd.DataFrame(rows)
    bs.to_csv(out("r19_ablation_bootstrap.csv"), index=False)
    pd.set_option("display.width", 250)
    print(ex.drop(columns=["note"]).to_string(index=False))
    print(bs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
