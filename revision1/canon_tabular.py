"""Canonical re-run of the non-sequence methods (copy of run_tabular.py's method
definitions, same hyper-parameters and seeds) with fixes (a)+(b) from canon_common, plus
validation-split predictions so that model selection can be done on validation.

Run:  CANON_SHARD=<name> .venv/bin/python revision1/canon_tabular.py \
          --targets active_reflective --modes full --methods all
"""
import argparse
import json

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import SVC

import canon_common as C
from cluster_models import assign_nearest, density_peaks, fuzzy_cmeans
from run_tabular import (CLUSTER_FIT_N, K_CLUSTERS, PCA_DIM, SVM_C_GRID, SVM_TRAIN_N,
                         SVM_TUNE_N)

ALL = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm", "fcm_svm",
       "spectral_svm", "dpc_svm"]


def _sub(rng, n, cap):
    return rng.choice(n, size=min(n, cap), replace=False)


def centres(name, Z, seed):
    if name == "kmeans":
        return KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=seed).fit(Z).cluster_centers_
    if name == "fcm":
        return fuzzy_cmeans(Z, K_CLUSTERS, seed=seed)[0]
    if name == "spectral":
        sc = SpectralClustering(n_clusters=K_CLUSTERS, affinity="nearest_neighbors",
                                n_neighbors=10, assign_labels="kmeans", random_state=seed,
                                n_jobs=-1).fit(Z)
        return np.vstack([Z[sc.labels_ == c].mean(0) for c in range(K_CLUSTERS)])
    if name == "dpc":
        return density_peaks(Z, K_CLUSTERS, seed=seed)[0]
    raise ValueError(name)


def svm_pipeline(cname, X, y, tr, va, te, seed, cluster_fit_n=CLUSTER_FIT_N,
                 svm_train_n=SVM_TRAIN_N):
    rng = np.random.default_rng(seed)
    Xtr, ytr = X[tr], y[tr]
    pca = PCA(n_components=PCA_DIM, random_state=seed).fit(Xtr)
    Ztr, Zva, Zte = pca.transform(Xtr), pca.transform(X[va]), pca.transform(X[te])
    fit_idx = _sub(rng, len(Ztr), cluster_fit_n)
    Cc = centres(cname, Ztr[fit_idx], seed)
    oh = lambda Z: np.hstack([Z, np.eye(K_CLUSTERS)[assign_nearest(Z, Cc)]])
    Ftr, Fva, Fte = oh(Ztr), oh(Zva), oh(Zte)
    v_idx = _sub(rng, len(Fva), 10000)
    t_idx = _sub(rng, len(Ftr), SVM_TUNE_N)
    best, bestC = -1, SVM_C_GRID[0]
    for c in SVM_C_GRID:
        mm = SVC(C=c, kernel="rbf", gamma="scale", cache_size=1000,
                 random_state=seed).fit(Ftr[t_idx], ytr[t_idx])
        sc = f1_score(y[va][v_idx], mm.predict(Fva[v_idx]), average="macro",
                      zero_division=0)
        if sc > best:
            best, bestC = sc, c
    s_idx = _sub(rng, len(Ftr), svm_train_n)
    svm = SVC(C=bestC, kernel="rbf", gamma="scale", cache_size=1000,
              random_state=seed).fit(Ftr[s_idx], ytr[s_idx])
    return svm.predict(Fte), svm.predict(Fva), dict(C=bestC, tune_val_f1=round(best, 4),
                                                    cluster_fit_n=len(fit_idx),
                                                    svm_train_n=len(s_idx))


def run(target, mode, methods, seeds):
    task = C.standardise(C.load_task(target, mode=mode))
    s = task["split"]
    tr, va, te = s == "train", s == "val", s == "test"
    X, y = task["Xt"], task["y"]
    maj = int(np.bincount(y[tr], minlength=3).argmax())
    print(f"=== {target}[{mode}] train={tr.sum()} val={va.sum()} test={te.sum()} "
          f"n_features={X.shape[1]} std_log={json.dumps(task['std_log'])[:400]}", flush=True)
    vf = lambda pv: float(f1_score(y[va], pv, average="macro", zero_division=0))
    for seed in seeds:
        for m in methods:
            with _T() as tm:
                notes = ""
                if m == "majority":
                    p, pv = np.full(te.sum(), maj), np.full(va.sum(), maj)
                elif m == "persistence":
                    pr, prv = task["persist"][te], task["persist"][va]
                    p = np.where(np.isnan(pr), maj, pr).astype(int)
                    pv = np.where(np.isnan(prv), maj, prv).astype(int)
                    notes = f"undefined_at_t={float(np.isnan(pr).mean()):.4f}"
                elif m == "logreg":
                    mdl = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                                             random_state=seed).fit(X[tr], y[tr])
                    p, pv = mdl.predict(X[te]), mdl.predict(X[va])
                elif m == "rf":
                    mdl = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                 n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
                    p, pv = mdl.predict(X[te]), mdl.predict(X[va])
                elif m == "xgboost":
                    from xgboost import XGBClassifier
                    mdl = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                                        subsample=0.8, colsample_bytree=0.8,
                                        tree_method="hist", objective="multi:softmax",
                                        num_class=3, random_state=seed, n_jobs=-1,
                                        early_stopping_rounds=30, eval_metric="mlogloss")
                    mdl.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                    p, pv = mdl.predict(X[te]), mdl.predict(X[va])
                    notes = f"best_iteration={mdl.best_iteration}"
                elif m.endswith("_svm"):
                    p, pv, info = svm_pipeline(m[:-4], X, y, tr, va, te, seed)
                    notes = ";".join(f"{k}={v}" for k, v in info.items())
                else:
                    raise ValueError(m)
            C.record(task, m, seed, p, tm.dt, val_macro_f1=vf(pv), p_val=pv, notes=notes)


class _T:
    def __enter__(self):
        import time
        self.t = time.time()
        return self

    def __exit__(self, *a):
        import time
        self.dt = time.time() - self.t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--modes", default="full")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    meths = ALL if a.methods == "all" else a.methods.split(",")
    for mode in a.modes.split(","):
        for t in a.targets.split(","):
            run(t, mode, meths, C.SEEDS[:a.seeds])
