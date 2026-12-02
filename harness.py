"""Shared evaluation harness: identical metrics, splits and bookkeeping for every method."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score)

from config import PROC_DIR, RESULTS_DIR, SEED

SEEDS = [SEED + i for i in range(5)]
PRED_DIR = PROC_DIR / "preds"
PRED_DIR.mkdir(exist_ok=True)
# Parallel workers each write their own shard (RUN_SUFFIX); aggregate.py globs them.
_SFX = os.environ.get("RUN_SUFFIX", "")
RUNS_CSV = RESULTS_DIR / f"model_runs{_SFX}.csv"
PRES_CSV = RESULTS_DIR / f"per_presentation_scores{_SFX}.csv"


def metrics(y, p):
    return dict(accuracy=float((y == p).mean()),
                macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
                balanced_acc=float(balanced_accuracy_score(y, p)),
                kappa=float(cohen_kappa_score(y, p)))


def record(task, method, seed, preds_test, fit_seconds, notes="", extra=None):
    """Score a method on the test split, append to the run CSVs, store predictions."""
    te = task["split"] == "test"
    y = task["y"][te]
    p = np.asarray(preds_test).astype(int)
    assert p.shape == y.shape, (p.shape, y.shape)
    row = dict(target=task["target"], mode=task["mode"], method=method, seed=seed,
               n_train=int((task["split"] == "train").sum()), n_test=int(te.sum()),
               fit_seconds=round(float(fit_seconds), 2), notes=notes, **metrics(y, p))
    if extra:
        row.update(extra)
    _append(RUNS_CSV, row)

    pres = task["rows"].code_presentation.to_numpy()[te]
    rows = []
    for cp in np.unique(pres):
        m = pres == cp
        rows.append(dict(target=task["target"], mode=task["mode"], method=method,
                         seed=seed, code_presentation=cp, n=int(m.sum()),
                         macro_f1=float(f1_score(y[m], p[m], average="macro",
                                                 zero_division=0)),
                         accuracy=float((y[m] == p[m]).mean())))
    _append(PRES_CSV, pd.DataFrame(rows))
    np.save(PRED_DIR / f"{task['target']}__{task['mode']}__{method}__{seed}.npy",
            p.astype(np.int8))
    print(f"  {method:22s} seed={seed} macroF1={row['macro_f1']:.4f} "
          f"bacc={row['balanced_acc']:.4f} kappa={row['kappa']:.4f} "
          f"({row['fit_seconds']}s)", flush=True)
    return row


def _append(path, row):
    df = row if isinstance(row, pd.DataFrame) else pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def splits(task):
    s = task["split"]
    return s == "train", s == "val", s == "test"


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t
