"""Shared helpers for the revision-1 analyses.

Everything here REUSES the main protocol: dataset.load_task (instances, labels, cut
points, splits), the XGBoost settings of run_tabular.py, and harness.metrics. Nothing in
this package writes to code/results/ or data/processed/: outputs go to
code/results/revision1/ only (harness.record is deliberately NOT used, because it appends
to code/results/model_runs*.csv).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from config import PROC_DIR, RESULTS_DIR, SEED  # noqa: E402
from harness import PRED_DIR, SEEDS, metrics  # noqa: E402

np.seterr(all="ignore")

OUT = RESULTS_DIR / "revision1"
OUT.mkdir(parents=True, exist_ok=True)
INDICES3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
SEEDS3 = SEEDS[:3]          # 20260928, 20260929, 20260930
N_JOBS = int(__import__("os").environ.get("XGB_THREADS", "-1"))


DROP_FEATURES = ["delta__week_norm"]   # feature fix 2: constant 1/38 up to float32
                                       # rounding; z-scoring turned it into a +-1 artefact


def fix_task(task):
    """Feature fix 2: remove delta__week_norm (and anything in DROP_FEATURES) from the
    tabular matrix. Returns the task with Xt / tab_names updated in place."""
    keep = [i for i, n in enumerate(task["tab_names"]) if n not in DROP_FEATURES]
    task["Xt"] = task["Xt"][:, keep]
    task["tab_names"] = [task["tab_names"][i] for i in keep]
    return task


def standardise_with(task, train_mask):
    """dataset.standardise (z-score within module, training statistics only) with
    feature fix 1: statistics in float64, and every column whose float64 sd on the
    module's training rows is < 1e-6 is set to 0 for that module (the float32 guard let
    e.g. stat__n_weeks_grid in GGG - one 2013 presentation - through, giving 2014 z-scores
    of several hundred). Modules with < 50 training rows use pooled training statistics,
    as in the original."""
    mods = task["rows"].code_module.to_numpy()
    Xt = task["Xt"].astype(np.float64)
    out = np.zeros_like(Xt)
    for m in np.unique(mods):
        sel, selr = (mods == m), (mods == m) & train_mask
        if selr.sum() < 50:
            selr = train_mask
        mu, sd = Xt[selr].mean(0), Xt[selr].std(0)
        const = sd < 1e-6
        z = (Xt[sel] - mu) / np.where(const, 1.0, sd)
        z[:, const] = 0.0
        out[sel] = z
    return np.nan_to_num(out).astype(np.float32)


def xgb_fit_predict(Xtr, ytr, Xva, yva, Xte, seed, n_class=3):
    """Exactly the XGBoost configuration of run_tabular.py (paper Table 4)."""
    from xgboost import XGBClassifier
    # classes absent from training would break multi:softmax; remap if needed
    m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", objective="multi:softmax",
                      num_class=n_class, random_state=seed, n_jobs=N_JOBS,
                      early_stopping_rounds=30, eval_metric="mlogloss")
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict(Xte).astype(int), int(m.best_iteration)


def all_metrics(y, p):
    return metrics(np.asarray(y).astype(int), np.asarray(p).astype(int))


def block_scores(y, p, blocks):
    from sklearn.metrics import f1_score, balanced_accuracy_score
    out = []
    for b in np.unique(blocks):
        m = blocks == b
        out.append(dict(block=b, n=int(m.sum()),
                        macro_f1=float(f1_score(y[m], p[m], average="macro",
                                                zero_division=0)),
                        balanced_acc=float(balanced_accuracy_score(y[m], p[m])),
                        accuracy=float((y[m] == p[m]).mean())))
    return out


def load_cuts():
    import json
    return json.load(open(RESULTS_DIR / "dataset_log.json"))[
        "empirical_quantile_cuts_train_only"]


def cut3(x, c):
    """dataset._cut on a numpy array (NaN stays NaN)."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    if len(set(np.round(c, 10))) < 2:
        out[ok] = np.where(x[ok] < 0, 0, np.where(x[ok] == 0, 1, 2))
    else:
        out[ok] = np.where(x[ok] <= c[0], 0, np.where(x[ok] <= c[1], 1, 2))
    return out
