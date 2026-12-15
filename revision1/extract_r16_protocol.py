"""Per-run training settings actually recorded for every model family (validation
selection, early stopping, chosen SVM C, cluster-fit and SVM subsample sizes).

Reads : results/model_runs*.csv (the `notes` column written by harness.record)
Writes: results/revision1/details/r16_run_settings.csv
        results/revision1/details/r16_run_settings_summary.csv

Run:  cd code && .venv/bin/python revision1/extract_r16_protocol.py
"""
import re

import pandas as pd

from extract_common import RESULTS_DIR, out


def parse(note):
    d = {}
    if not isinstance(note, str):
        return d
    for part in re.split(r"[;]", note):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                d[k.strip()] = float(v)
            except ValueError:
                d[k.strip()] = v
    return d


def main():
    runs = pd.concat([pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("model_runs*.csv"))],
                     ignore_index=True)
    runs = runs[~runs.method.str.endswith("_smoke")].drop_duplicates(
        ["target", "mode", "method", "seed"], keep="last")
    p = pd.DataFrame([parse(n) for n in runs.notes], index=runs.index)
    full = pd.concat([runs[["target", "mode", "method", "seed", "n_train", "n_test",
                            "fit_seconds", "macro_f1"]], p], axis=1)
    full.to_csv(out("r16_run_settings.csv"), index=False)
    num = [c for c in ["best_iteration", "C", "val_f1", "cluster_fit_n", "svm_train_n",
                       "n_sv", "val_macro_f1", "epochs_max", "k"] if c in full]
    summ = (full[full["mode"] == "full"].groupby(["target", "method"])[num]
            .agg(["min", "max"]).round(4))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.dropna(axis=1, how="all").reset_index()
    summ.to_csv(out("r16_run_settings_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
