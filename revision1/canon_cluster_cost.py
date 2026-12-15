"""Clustering cost on the canonical (fixed) active_reflective task.

Part 1  timing + memory.  Spectral (sklearn, sparse 10-NN affinity) and density peaks
        (cluster_models.density_peaks, dense n x n distance matrix) are fitted on n
        PCA-50 training rows, n in {5k, 10k, 20k, 40k}. Every (method, n) runs in a fresh
        subprocess so its peak resident memory (ru_maxrss) is its own. A size whose dense
        matrices would not fit in free RAM is recorded as "not run" with the analytic
        storage, never extrapolated silently.
Part 2  sensitivity of the pipeline to the clustering subsample on the VALIDATION split
        (seed 20260928): cluster fit on 5k vs 20k (SVM on 10k), plus SVM on 20k (cluster
        fit 5k), for the four clustering -> SVM pipelines.

Outputs (code/results/revision1/canonical/cluster_cost/):
  cluster_cost_timing.csv, cluster_cost_subsample_val.csv
Run:  .venv/bin/python revision1/canon_cluster_cost.py [--part 1|2|all] [--max-n 40000]
"""
import argparse
import json
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import canon_common as C

OUT = C.CANON / "cluster_cost"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = C.PROC_DIR / "revision1" / "ar_train_pca50.npy"


def pca_cache():
    if not CACHE.exists():
        from sklearn.decomposition import PCA
        task = C.standardise(C.load_task("active_reflective"))
        tr = task["split"] == "train"
        Z = PCA(n_components=50, random_state=C.SEED).fit_transform(task["Xt"][tr])
        np.save(CACHE, Z.astype(np.float64))
    return np.load(CACHE)


def child(method, n):
    """Runs inside a fresh process; prints one JSON line."""
    Z = pca_cache()
    idx = np.random.default_rng(C.SEED).choice(len(Z), n, replace=False)
    Z = Z[idx]
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    if method == "spectral":
        from sklearn.cluster import SpectralClustering
        sc = SpectralClustering(n_clusters=3, affinity="nearest_neighbors", n_neighbors=10,
                                assign_labels="kmeans", random_state=C.SEED, n_jobs=-1).fit(Z)
        nnz = int(sc.affinity_matrix_.nnz)
        storage = nnz * (8 + 4) + (n + 1) * 4
        note = f"affinity nnz={nnz} (sparse CSR, float64 data + int32 indices)"
    else:
        from cluster_models import density_peaks
        density_peaks(Z, 3, seed=C.SEED)
        storage = n * n * 8
        note = "dense n x n float64 distance matrix (cdist)"
    dt = time.time() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # bytes on macOS
    print(json.dumps(dict(method=method, n=n, seconds=round(dt, 2),
                          main_matrix_bytes=int(storage),
                          main_matrix_gb=round(storage / 1e9, 4),
                          peak_rss_gb=round(peak / 1e9, 3),
                          rss_before_fit_gb=round(base / 1e9, 3), note=note)), flush=True)


def free_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pg = 16384
    v = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in out.splitlines()[1:]
         if ":" in l and l.split(":")[1].strip(" .").isdigit()}
    return (v.get("Pages free", 0) + v.get("Pages inactive", 0) +
            v.get("Pages speculative", 0)) * pg / 1e9


def part1(max_n):
    pca_cache()
    rows = []
    for n in [5000, 10000, 20000, 40000]:
        for m in ["spectral", "dpc"]:
            # density_peaks holds D, exp(-(D/dc)^2) and the upper-triangle index arrays
            # (2 x n^2/2 int64) + values at once: about 4 dense n x n float64 matrices.
            need = (4 * n * n * 8 / 1e9) if m == "dpc" else 2.0
            fr = free_gb()
            if n > max_n or need > 0.8 * fr:
                rows.append(dict(method=m, n=n, seconds=np.nan,
                                 main_matrix_gb=round((n * n * 8 if m == "dpc" else np.nan)
                                                      / 1e9, 4),
                                 note=f"NOT RUN: estimated peak {need:.1f} GB vs "
                                      f"{fr:.1f} GB free (or n > --max-n)"))
                print(rows[-1], flush=True)
                continue
            r = subprocess.run([sys.executable, __file__, "--child", m, str(n)],
                               capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if line:
                rows.append(json.loads(line[-1]))
            else:
                rows.append(dict(method=m, n=n, note="FAILED: " + r.stderr[-300:]))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cluster_cost_timing.csv", index=False)


def part2():
    from canon_tabular import svm_pipeline
    from sklearn.metrics import f1_score
    task = C.standardise(C.load_task("active_reflective"))
    s = task["split"]
    tr, va, te = s == "train", s == "val", s == "test"
    rows = []
    for cname in ["kmeans", "fcm", "spectral", "dpc"]:
        for cfn, svn in [(5000, 10000), (20000, 10000), (5000, 20000)]:
            t0 = time.time()
            _, pv, info = svm_pipeline(cname, task["Xt"], task["y"], tr, va, te, C.SEED,
                                       cluster_fit_n=cfn, svm_train_n=svn)
            rows.append(dict(pipeline=f"{cname}_svm", cluster_fit_n=cfn, svm_train_n=svn,
                             seed=C.SEED, val_macro_f1=float(
                                 f1_score(task["y"][va], pv, average="macro",
                                          zero_division=0)),
                             seconds=round(time.time() - t0, 1), **{
                                 k: v for k, v in info.items()
                                 if k not in ("cluster_fit_n", "svm_train_n")}))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "cluster_cost_subsample_val.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--max-n", type=int, default=40000)
    a = ap.parse_args()
    if a.part in ("1", "all"):
        part1(a.max_n)
    if a.part in ("2", "all"):
        part2()
