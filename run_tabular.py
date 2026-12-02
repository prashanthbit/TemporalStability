"""Stage 4: baselines and the static clustering -> SVM pipelines, one shared protocol.

Methods
  majority      predict the training-majority class
  persistence   label at t+1 = label at t (train majority where the week-t index is
                undefined); the number reviewers will look for
  logreg        multinomial logistic regression
  rf            random forest
  xgboost       XGBoost (hist); needs libomp (brew install libomp on macOS)
  {kmeans,fcm,spectral,dpc}_svm
                the author's published static pipelines, re-run under this protocol:
                cluster the week-<=t feature vectors, then an RBF-SVM predicts the
                week-t+1 label from [PCA-50 features + cluster one-hot].
                Clustering is fitted on a seeded subsample (spectral and DPC are
                O(n^2); see results/scaling_notes.json for the measured limits).

Run (full):   python run_tabular.py --targets all --methods all
Run (smoke):  python run_tabular.py --targets active_reflective --methods majority,persistence,logreg --seeds 1 --limit-train 20000
"""
import argparse
import json
import time

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import SVC

# numpy 2.x raises spurious FP flags from the BLAS matmul kernel on this machine even
# when inputs and outputs are finite (verified in stage 3); silence them.
np.seterr(all="ignore")

from cluster_models import assign_nearest, density_peaks, fuzzy_cmeans
from config import RESULTS_DIR, SEED
from dataset import TARGETS, load_task, standardise
from harness import SEEDS, Timer, record, splits

K_CLUSTERS = 3          # fixed: mirrors the 3 label classes and the published pipelines
CLUSTER_FIT_N = 5000    # subsample used to FIT the clustering (spectral/DPC are O(n^2))
SVM_TRAIN_N = 10000     # subsample used to fit the final RBF-SVM (measured cost:
                        # 66 s fit+predict at 10k vs 134 s at 20k, test macro-F1 0.5075
                        # vs 0.5121 on active_reflective seed 0 -> 10k is the fair cap)
SVM_TUNE_N = 5000       # subsample used for the C search on the validation split
SVM_C_GRID = [1.0, 10.0]
PCA_DIM = 50
SCALING = {}


def _sub(rng, n, cap):
    return rng.choice(n, size=min(n, cap), replace=False)


def cluster_centres(name, Xfit, seed):
    t0 = time.time()
    if name == "kmeans":
        km = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=seed).fit(Xfit)
        C = km.cluster_centers_
    elif name == "fcm":
        C, _ = fuzzy_cmeans(Xfit, K_CLUSTERS, seed=seed)
    elif name == "spectral":
        sc = SpectralClustering(n_clusters=K_CLUSTERS, affinity="nearest_neighbors",
                                n_neighbors=10, assign_labels="kmeans",
                                random_state=seed, n_jobs=-1).fit(Xfit)
        C = np.vstack([Xfit[sc.labels_ == c].mean(0) for c in range(K_CLUSTERS)])
    elif name == "dpc":
        C, _ = density_peaks(Xfit, K_CLUSTERS, seed=seed)
    else:
        raise ValueError(name)
    SCALING.setdefault(name, []).append(dict(n_fit=len(Xfit), seconds=time.time() - t0))
    return C


def run_target(target, mode, methods, seeds, limit_train):
    task = standardise(load_task(target, mode=mode))
    tr, va, te = splits(task)
    if limit_train:
        idx = np.where(tr)[0]
        keep = np.random.default_rng(SEED).choice(idx, size=min(limit_train, len(idx)),
                                                  replace=False)
        tr = np.zeros_like(tr); tr[keep] = True
    X, y = task["Xt"], task["y"]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    maj = np.bincount(ytr, minlength=3).argmax()
    print(f"\n=== {target} [{mode}]  train={tr.sum()} val={va.sum()} test={te.sum()}")

    for seed in seeds:
        rng = np.random.default_rng(seed)
        for method in methods:
            if method == "majority":
                with Timer() as tm:
                    p = np.full(te.sum(), maj)
                record(task, method, seed, p, tm.dt)
            elif method == "persistence":
                with Timer() as tm:
                    pr = task["persist"][te]
                    p = np.where(np.isnan(pr), maj, pr).astype(int)
                record(task, method, seed, p, tm.dt,
                       notes=f"undefined_at_t={float(np.isnan(pr).mean()):.4f}")
            elif method == "logreg":
                with Timer() as tm:
                    m = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1,
                                           random_state=seed).fit(Xtr, ytr)
                    p = m.predict(Xte)
                record(task, method, seed, p, tm.dt)
            elif method == "rf":
                with Timer() as tm:
                    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               n_jobs=-1, random_state=seed).fit(Xtr, ytr)
                    p = m.predict(Xte)
                record(task, method, seed, p, tm.dt)
            elif method == "xgboost":
                from xgboost import XGBClassifier
                with Timer() as tm:
                    m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                                      subsample=0.8, colsample_bytree=0.8,
                                      tree_method="hist", objective="multi:softmax",
                                      num_class=3, random_state=seed, n_jobs=-1,
                                      early_stopping_rounds=30, eval_metric="mlogloss")
                    m.fit(Xtr, ytr, eval_set=[(X[va], y[va])], verbose=False)
                    p = m.predict(Xte)
                record(task, method, seed, p, tm.dt,
                       notes=f"best_iteration={m.best_iteration}")
            elif method.endswith("_svm"):
                cname = method[:-4]
                with Timer() as tm:
                    pca = PCA(n_components=PCA_DIM, random_state=seed).fit(Xtr)
                    Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
                    fit_idx = _sub(rng, len(Ztr), CLUSTER_FIT_N)
                    C = cluster_centres(cname, Ztr[fit_idx], seed)
                    ctr = np.eye(K_CLUSTERS)[assign_nearest(Ztr, C)]
                    cte = np.eye(K_CLUSTERS)[assign_nearest(Zte, C)]
                    Ftr = np.hstack([Ztr, ctr]); Fte = np.hstack([Zte, cte])
                    # C chosen on the VALIDATION split only (never on test)
                    Zva = pca.transform(X[va])
                    Fva = np.hstack([Zva, np.eye(K_CLUSTERS)[assign_nearest(Zva, C)]])
                    v_idx = _sub(rng, len(Fva), 10000)
                    t_idx = _sub(rng, len(Ftr), SVM_TUNE_N)
                    best, bestC = -1, SVM_C_GRID[0]
                    for c in SVM_C_GRID:
                        mm = SVC(C=c, kernel="rbf", gamma="scale", cache_size=1000,
                                 random_state=seed).fit(Ftr[t_idx], ytr[t_idx])
                        sc = f1_score(y[va][v_idx], mm.predict(Fva[v_idx]),
                                      average="macro", zero_division=0)
                        if sc > best:
                            best, bestC = sc, c
                    s_idx = _sub(rng, len(Ftr), SVM_TRAIN_N)
                    svm = SVC(C=bestC, kernel="rbf", gamma="scale", cache_size=1000,
                              random_state=seed).fit(Ftr[s_idx], ytr[s_idx])
                    p = svm.predict(Fte)
                record(task, method, seed, p, tm.dt,
                       notes=f"k={K_CLUSTERS};cluster_fit_n={min(len(Ztr), CLUSTER_FIT_N)};"
                             f"svm_train_n={len(s_idx)};C={bestC};val_f1={best:.4f};"
                             f"n_sv={int(svm.n_support_.sum())}")
            else:
                raise ValueError(method)


ALL_METHODS = ["majority", "persistence", "logreg", "rf", "xgboost",
               "kmeans_svm", "fcm_svm", "spectral_svm", "dpc_svm"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="all")
    ap.add_argument("--modes", default="full")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    a = ap.parse_args()
    tgts = TARGETS if a.targets == "all" else a.targets.split(",")
    mths = ALL_METHODS if a.methods == "all" else a.methods.split(",")
    for mode in a.modes.split(","):
        for t in tgts:
            run_target(t, mode, mths, SEEDS[a.seed_start:a.seeds], a.limit_train)
    if SCALING:
        with open(RESULTS_DIR / "scaling_notes.json", "w") as f:
            json.dump(SCALING, f, indent=2)
