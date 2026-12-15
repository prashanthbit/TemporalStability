"""Spectral / density-peak scaling: measured times, the extrapolation rule behind
2,780 s / 517 s / 165 GB, alternative extrapolations, and where the 0.005 macro-F1
'subsampling cost' comes from.

Reads : results/clustering_scaling.csv (scaling_check.py), results/scaling_notes.json
        (in-pipeline cluster-fit times, run_tabular.py)
Writes: results/revision1/details/r111_scaling.csv
        results/revision1/details/r111_scaling_summary.json

Run:  cd code && .venv/bin/python revision1/extract_r111_scaling.py
"""
import json

import numpy as np
import pandas as pd

from extract_common import RESULTS_DIR, dump_json, out

N_FULL = 143820          # train-split instances, active_reflective (dataset_log.json)


def main():
    cs = pd.read_csv(RESULTS_DIR / "clustering_scaling.csv")
    meas = cs[cs.error.isna() | (cs.error == "")].copy()
    rows, S = [], {}
    for m in ["spectral", "dpc"]:
        s = meas[meas.method == m].sort_values("n")
        k = s.seconds / s.n ** 2
        k_med = float(k.median())
        # log-log slope between the two largest sizes and over all sizes
        b_top = float(np.log(s.seconds.iloc[-1] / s.seconds.iloc[-2]) /
                      np.log(s.n.iloc[-1] / s.n.iloc[-2]))
        b_all, a_all = np.polyfit(np.log(s.n), np.log(s.seconds), 1)
        for r in s.itertuples():
            rows.append(dict(method=m, n=r.n, seconds_measured=r.seconds,
                             seconds_over_n2=r.seconds / r.n ** 2))
        S[m] = dict(
            measured=dict(zip(s.n.astype(int).tolist(), s.seconds.tolist())),
            rule="t(N) = median_n(t_n / n^2) * N^2 over the 5 measured sizes "
                 "(scaling_check.py)",
            k_median=k_med,
            extrapolated_seconds_paper_rule=k_med * N_FULL ** 2,
            extrapolated_seconds_anchored_at_20k_quadratic=float(
                s.seconds.iloc[-1] * (N_FULL / s.n.iloc[-1]) ** 2),
            loglog_slope_10k_to_20k=b_top,
            extrapolated_seconds_anchored_at_20k_with_that_slope=float(
                s.seconds.iloc[-1] * (N_FULL / s.n.iloc[-1]) ** b_top),
            loglog_slope_all_sizes=float(b_all),
            extrapolated_seconds_loglog_fit_all=float(np.exp(a_all) * N_FULL ** b_all),
            dense_matrix_gb_float64=N_FULL ** 2 * 8 / 1e9,
            dense_matrix_gb_float32=N_FULL ** 2 * 4 / 1e9)
    S["spectral"]["implementation_note"] = (
        "run_tabular/scaling_check use sklearn SpectralClustering(affinity="
        "'nearest_neighbors', n_neighbors=10): the affinity is a SPARSE k-NN graph "
        "(about n*10 stored entries), not a dense n x n matrix, so the 165 GB figure "
        "(n^2 x 8 bytes, float64) does not describe this implementation's memory need")
    S["dpc"]["implementation_note"] = (
        "cluster_models.density_peaks builds the dense float64 distance matrix "
        "scipy.spatial.distance.cdist(X, X): n^2 x 8 bytes is exact for it")
    S["n_full_training"] = N_FULL
    S["in_pipeline_cluster_fit_seconds_at_5000"] = json.load(
        open(RESULTS_DIR / "scaling_notes.json"))
    S["subsampling_cost_0_005"] = (
        "Source is a code comment (run_tabular.py SVM_TRAIN_N) and code/README.md only: "
        "'66 s fit+predict at 10k vs 134 s at 20k, test macro-F1 0.5075 vs 0.5121 on "
        "active_reflective seed 0'. It compares the SVM TRAINING subsample (10k vs 20k), "
        "with the clustering fit at 5,000 in both, evaluated on the TEST split, one seed, "
        "pipeline not recorded. No results file holds these two numbers, and no run "
        "varied the 5,000-instance clustering subsample.")
    pd.DataFrame(rows).to_csv(out("r111_scaling.csv"), index=False)
    dump_json(S, "r111_scaling_summary.json")
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
