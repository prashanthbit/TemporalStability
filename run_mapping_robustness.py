"""Forecasting runs for the mapping-robustness analysis (and the permutation nulls).

Every run uses the SAME cohort, split, features, cut-point rule, seeds and metrics as the
headline experiment (dataset.load_task / standardise, run_temporal.train_one, the XGBoost
configuration of run_tabular). Only the LABEL DEFINITION changes.

Results go to results/mapping_robustness_runs*.csv -- never to the headline shards.

Run (one variant):  python run_mapping_robustness.py --variants B_ours
Run (null):         python run_mapping_robustness.py --null within_learner
Smoke:              python run_mapping_robustness.py --variants D_twopole --seeds 1 \
                        --methods majority,persistence --modes full
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

np.seterr(all="ignore")

from config import PROC_DIR, RESULTS_DIR, SEED
from dataset import load_task, standardise
from mapping_variants import MODEL_INDICES, build_variants, cut3, index_types, weekly_frame
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score)

KEY = ["code_module", "code_presentation", "id_student"]
SEEDS = [SEED + i for i in range(5)]
_SFX = os.environ.get("RUN_SUFFIX", "")
OUT_CSV = RESULTS_DIR / f"mapping_robustness_runs{_SFX}.csv"


# ------------------------------------------------------------------- label construction
def variant_labels(vname, iname, suffix="", permute=None, seed=SEED):
    """Labels for one variant index on the modelling instance list.

    Returns (labels_df[sp_index, t, cls, persist], cuts, n_defined).
    `cls`     = 3-class discretisation of the index at week t+1
    `persist` = the same rule applied to the index at week t (the persistence baseline)
    Cut points are the 1/3 and 2/3 empirical quantiles of the TRAIN rows only.
    permute in {None, "within_learner", "global"} shuffles the t+1 labels as a null.
    """
    col = f"vidx_{vname}__{iname}"
    vi = pd.read_parquet(PROC_DIR / "variant_weekly_indices.parquet",
                         columns=KEY + ["week", col])
    sp = pd.read_parquet(PROC_DIR / f"model_student_presentations{suffix}.parquet",
                         columns=KEY + ["sp_index"])
    rows = pd.read_parquet(PROC_DIR / f"model_instances{suffix}.parquet",
                           columns=["sp_index", "t", "split"])
    vi = vi.merge(sp, on=KEY, how="inner")[["sp_index", "week", col]]
    cur = vi.rename(columns={"week": "t", col: "cur"})
    nxt = vi.assign(t=vi.week - 1).rename(columns={col: "nxt"})[["sp_index", "t", "nxt"]]
    d = (rows.merge(cur, on=["sp_index", "t"], how="left", validate="one_to_one")
              .merge(nxt, on=["sp_index", "t"], how="left", validate="one_to_one"))
    cuts = d.loc[d.split == "train", "nxt"].dropna().quantile([1 / 3, 2 / 3]).tolist()
    d["cls"] = cut3(d["nxt"], cuts)
    d["persist"] = cut3(d["cur"], cuts)
    if permute:
        rng = np.random.default_rng(seed)
        if permute == "global":
            for s in ["train", "val", "test"]:
                m = (d.split == s) & d.cls.notna()
                v = d.loc[m, "cls"].to_numpy()
                d.loc[m, "cls"] = rng.permutation(v)
        elif permute == "within_learner":
            def shuffle(g):
                v = g.to_numpy()
                ok = ~np.isnan(v)
                v[ok] = rng.permutation(v[ok])
                return pd.Series(v, index=g.index)
            d["cls"] = d.groupby("sp_index", observed=True)["cls"].transform(shuffle)
        else:
            raise ValueError(permute)
    return d[["sp_index", "t", "cls", "persist"]], cuts, int(d.cls.notna().sum())


# ------------------------------------------------------------------------- run one cell
def _metrics(y, p):
    return dict(accuracy=float((y == p).mean()),
                macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
                balanced_acc=float(balanced_accuracy_score(y, p)),
                kappa=float(cohen_kappa_score(y, p)))


def _append(row):
    pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=not Path(OUT_CSV).exists(),
                               index=False)


def run_cell(vname, iname, spec, mode, methods, seeds, suffix="", permute=None,
             epochs=15, label_tag=None):
    tag = label_tag or vname
    lab, cuts, n_def = variant_labels(vname, iname, suffix=suffix, permute=permute)
    task = standardise(load_task(iname, mode=mode, labels=lab,
                                 exclude_types=index_types(spec), suffix=suffix))
    tr = task["split"] == "train"
    va = task["split"] == "val"
    te = task["split"] == "test"
    X, y = task["Xt"], task["y"]
    maj = int(np.bincount(y[tr], minlength=3).argmax())
    base = dict(variant=tag, index=iname, mode=mode, cohort=suffix or "retrospective",
                permute=permute or "none", n_train=int(tr.sum()), n_val=int(va.sum()),
                n_test=int(te.sum()), cut_low=cuts[0], cut_high=cuts[1],
                n_features=X.shape[1],
                train_class_shares="|".join(
                    f"{(y[tr] == c).mean():.4f}" for c in range(3)),
                test_class_shares="|".join(
                    f"{(y[te] == c).mean():.4f}" for c in range(3)))
    print(f"\n=== {tag}/{iname} [{mode}] train={tr.sum()} test={te.sum()} cuts={cuts}",
          flush=True)
    for seed in seeds:
        for method in methods:
            t0 = time.time()
            if method == "majority":
                p = np.full(int(te.sum()), maj)
            elif method == "persistence":
                pr = task["persist"][te]
                p = np.where(np.isnan(pr), maj, pr).astype(int)
            elif method == "xgboost":
                from xgboost import XGBClassifier
                # some alternative label definitions are degenerate enough that a class
                # is empty in training (e.g. a share whose 1/3 and 2/3 quantiles are both
                # 0). XGBoost needs contiguous classes, so relabel and map back.
                present = np.unique(np.concatenate([y[tr], y[va]]))
                remap = {c: i for i, c in enumerate(present)}
                inv = np.array(present)
                ytr_x = np.array([remap[c] for c in y[tr]])
                yva_x = np.array([remap[c] for c in y[va]])
                m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                                  subsample=0.8, colsample_bytree=0.8,
                                  tree_method="hist", objective="multi:softmax",
                                  num_class=len(present), random_state=seed, n_jobs=-1,
                                  early_stopping_rounds=30, eval_metric="mlogloss")
                m.fit(X[tr], ytr_x, eval_set=[(X[va], yva_x)], verbose=False)
                p = inv[m.predict(X[te]).astype(int)]
            elif method == "lstm":
                from run_temporal import train_one
                p, _ = train_one(task, "lstm", seed, epochs)
            else:
                raise ValueError(method)
            row = dict(base, method=method, seed=seed,
                       fit_seconds=round(time.time() - t0, 2),
                       **_metrics(y[te], np.asarray(p).astype(int)))
            _append(row)
            print(f"  {method:12s} seed={seed} macroF1={row['macro_f1']:.4f} "
                  f"acc={row['accuracy']:.4f} kappa={row['kappa']:.4f} "
                  f"({row['fit_seconds']}s)", flush=True)


ALL_METHODS = ["majority", "persistence", "xgboost", "lstm"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all")
    ap.add_argument("--indices", default="")
    ap.add_argument("--modes", default="full,family_strict")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--suffix", default="", help="dataset build suffix, e.g. _prefix")
    ap.add_argument("--null", default="", choices=["", "within_learner", "global"])
    a = ap.parse_args()

    variants, _ = build_variants(weekly_frame())
    vs = list(variants) if a.variants == "all" else a.variants.split(",")
    mths = ALL_METHODS if a.methods == "all" else a.methods.split(",")
    for v in vs:
        idxs = (a.indices.split(",") if a.indices else MODEL_INDICES[v])
        for i in idxs:
            for mode in a.modes.split(","):
                run_cell(v, i, variants[v][i], mode, mths, SEEDS[:a.seeds],
                         suffix=a.suffix, permute=a.null or None, epochs=a.epochs,
                         label_tag=(f"{v}+null_{a.null}" if a.null else v))
