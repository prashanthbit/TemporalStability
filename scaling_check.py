"""Measure how the two O(n^2) clustering methods (spectral, density peaks) scale, so the
paper can state their limit with numbers instead of asserting it.

Run:  python scaling_check.py
Out :  code/results/clustering_scaling.csv
"""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA

from cluster_models import density_peaks, fuzzy_cmeans
from config import RESULTS_DIR, SEED
from dataset import load_task, standardise
from harness import splits

SIZES = [1000, 2000, 5000, 10000, 20000]

if __name__ == "__main__":
    task = standardise(load_task("active_reflective"))
    tr, _, _ = splits(task)
    X = PCA(n_components=50, random_state=SEED).fit_transform(task["Xt"][tr])
    rng = np.random.default_rng(SEED)
    rows = []
    n_train = int(tr.sum())
    for n in SIZES:
        idx = rng.choice(len(X), n, replace=False)
        Z = X[idx]
        for name in ["kmeans", "fcm", "spectral", "dpc"]:
            t0 = time.time()
            try:
                if name == "kmeans":
                    KMeans(3, n_init=10, random_state=SEED).fit(Z)
                elif name == "fcm":
                    fuzzy_cmeans(Z, 3, seed=SEED)
                elif name == "spectral":
                    SpectralClustering(3, affinity="nearest_neighbors", n_neighbors=10,
                                       random_state=SEED, n_jobs=-1).fit(Z)
                else:
                    density_peaks(Z, 3, seed=SEED)
                dt, err = time.time() - t0, ""
            except Exception as e:                       # noqa: BLE001
                dt, err = time.time() - t0, str(e)[:120]
            pair_mem_gb = (n ** 2 * 8) / 1e9 if name in ("spectral", "dpc") else np.nan
            rows.append(dict(method=name, n=n, seconds=round(dt, 2),
                             pairwise_matrix_gb=pair_mem_gb, error=err))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    # extrapolation to the full training set, assuming the measured quadratic term
    ext = []
    for name in ["spectral", "dpc"]:
        s = df[(df.method == name) & (df.error == "")]
        if len(s) >= 2:
            k = (s.seconds / s.n ** 2).median()
            ext.append(dict(method=name, n=n_train, seconds=float(k * n_train ** 2),
                            pairwise_matrix_gb=(n_train ** 2 * 8) / 1e9,
                            error="EXTRAPOLATED from the quadratic fit, not run"))
    df = pd.concat([df, pd.DataFrame(ext)], ignore_index=True)
    df.to_csv(RESULTS_DIR / "clustering_scaling.csv", index=False)
    print(df.to_string(index=False))
