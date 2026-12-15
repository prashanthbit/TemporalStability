"""Canonical revision-1 re-run: shared fixes and bookkeeping.

The original pipeline modules are imported, never edited. Two fixes are applied here:

 (a) standardisation in float64. Within each module, features are z-scored with that
     module's TRAIN rows (as in dataset.standardise). A column whose train sd is < 1e-6
     (computed in float64) is treated as constant: it is DROPPED when it is constant over
     all train rows, and set to 0 for every row of a module in whose train rows it is
     constant. This removes the GGG artefact (stat__n_weeks_grid constant in GGG-2013J,
     z of several hundred in GGG-2014).
 (b) delta__week_norm is removed from every tabular input (a constant 1/38 that float32
     rounding turned into a week-dependent signal). The sequence tensor has no delta
     view, so it is unaffected; its features get fix (a) as well.

Outputs : code/results/revision1/canonical/        (tables, logs, figures)
          data/processed/revision1/preds/           (canonical predictions)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
np.seterr(all="ignore")

from config import PROC_DIR, RESULTS_DIR, SEED  # noqa: E402
import dataset as DS  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score  # noqa

CANON = RESULTS_DIR / "revision1" / "canonical"
RUNS_DIR = CANON / "runs"
CPRED = PROC_DIR / "revision1" / "preds"
for p in (CANON, RUNS_DIR, CPRED):
    p.mkdir(parents=True, exist_ok=True)

SEEDS = [SEED + i for i in range(5)]
SD_MIN = 1e-6
DROP_ALWAYS = {"delta__week_norm"}
SHARD = os.environ.get("CANON_SHARD", "main")


def load_task(target, mode="full", window=DS.WINDOW, labels=None, exclude_types=None,
              suffix=""):
    """dataset.load_task + fix (b)."""
    task = DS.load_task(target, mode=mode, window=window, labels=labels,
                        exclude_types=exclude_types, suffix=suffix)
    keep = [i for i, n in enumerate(task["tab_names"]) if n not in DROP_ALWAYS]
    task["Xt"] = task["Xt"][:, keep]
    task["tab_names"] = [task["tab_names"][i] for i in keep]
    return task


def standardise(task):
    """Fix (a): float64 within-module z-scores; constant-in-train columns removed."""
    tr = task["split"] == "train"
    mods = task["rows"].code_module.to_numpy()
    # statistics and the subtraction/division are done in float64 one module at a time
    # (memory), results stored in float32 as in the original pipeline
    gsd = task["Xt"][tr].astype(np.float64).std(0)
    keep = gsd >= SD_MIN
    dropped = [n for n, k in zip(task["tab_names"], keep) if not k]
    Xt = np.ascontiguousarray(task["Xt"][:, keep], dtype=np.float32)
    Xs = task["Xs"]                     # fresh array from load_task: in place
    names = [n for n, k in zip(task["tab_names"], keep) if k]
    zeroed = {}
    F = Xs.shape[2]
    for m in np.unique(mods):
        sel, selr = (mods == m), (mods == m) & tr
        if selr.sum() < 50:
            selr = tr
        A = Xt[selr].astype(np.float64)
        mu, sd = A.mean(0), A.std(0)
        del A
        const = sd < SD_MIN
        Z = (Xt[sel].astype(np.float64) - mu) / np.where(const, 1.0, sd)
        Z[:, const] = 0.0
        Xt[sel] = Z
        zeroed[m] = [names[i] for i in np.where(const)[0]]
        flat = Xs[selr].reshape(-1, F).astype(np.float64)
        mus, sds = flat.mean(0), flat.std(0)
        del flat
        cs = sds < SD_MIN
        Zs = (Xs[sel].astype(np.float64) - mus) / np.where(cs, 1.0, sds)
        Zs[:, :, cs] = 0.0
        Xs[sel] = Zs
        del Z, Zs
    task["Xt"] = np.nan_to_num(Xt)
    task["Xs"] = np.nan_to_num(Xs)
    task["tab_names"] = names
    task["std_log"] = dict(dropped_global=dropped, zeroed_within_module=zeroed,
                           max_abs_z_test=float(np.abs(task["Xt"][task["split"] == "test"])
                                                .max()))
    return task


def metrics(y, p):
    return dict(accuracy=float((y == p).mean()),
                macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
                balanced_acc=float(balanced_accuracy_score(y, p)),
                kappa=float(cohen_kappa_score(y, p)))


def _append(path, df):
    df.to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def record(task, method, seed, p_test, fit_seconds, val_macro_f1=np.nan, p_val=None,
           notes="", tag=""):
    te = task["split"] == "test"
    y = task["y"][te]
    p = np.asarray(p_test).astype(int)
    assert p.shape == y.shape
    row = dict(target=task["target"], mode=task["mode"], method=method, seed=seed,
               n_train=int((task["split"] == "train").sum()),
               n_val=int((task["split"] == "val").sum()), n_test=int(te.sum()),
               fit_seconds=round(float(fit_seconds), 2), val_macro_f1=val_macro_f1,
               notes=notes, **metrics(y, p))
    _append(RUNS_DIR / f"model_runs_{SHARD}.csv", pd.DataFrame([row]))
    np.save(CPRED / f"{task['target']}__{task['mode']}{tag}__{method}__{seed}.npy",
            p.astype(np.int8))
    if p_val is not None:
        np.save(CPRED / f"{task['target']}__{task['mode']}{tag}__{method}__{seed}__val.npy",
                np.asarray(p_val).astype(np.int8))
    print(f"  [{time.strftime('%H:%M:%S')}] {task['target']}/{task['mode']} {method:14s} "
          f"seed={seed} test_F1={row['macro_f1']:.4f} val_F1={val_macro_f1:.4f} "
          f"({row['fit_seconds']}s)", flush=True)
    return row


def load_runs():
    fs = sorted(RUNS_DIR.glob("model_runs_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["target", "mode", "method", "seed"], keep="last")


def load_preds(target, mode, method, val=False):
    out = {}
    for s in SEEDS:
        f = CPRED / f"{target}__{mode}__{method}__{s}{'__val' if val else ''}.npy"
        if f.exists():
            out[s] = np.load(f)
    return out
