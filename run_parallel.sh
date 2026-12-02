#!/bin/zsh
# Parallel completion of the tabular grid: one worker per target, each writing its own
# results shard (RUN_SUFFIX). aggregate.py merges all shards.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
P=./.venv/bin/python
RUN_SUFFIX=_w1 $P run_tabular.py --targets active_reflective --methods kmeans_svm,fcm_svm,spectral_svm,dpc_svm --seed-start 4 --seeds 5 > logs/w1.log 2>&1 &
RUN_SUFFIX=_w2 $P run_tabular.py --targets sensing_intuitive --methods all --seeds 5 > logs/w2.log 2>&1 &
RUN_SUFFIX=_w3 $P run_tabular.py --targets sensing_intuitive_modnorm --methods all --seeds 5 > logs/w3.log 2>&1 &
RUN_SUFFIX=_w4 $P run_tabular.py --targets sequential_global --methods all --seeds 5 > logs/w4.log 2>&1 &
RUN_SUFFIX=_w5 $P run_tabular.py --targets visual_verbal --methods majority,persistence,logreg,rf,xgboost --seeds 5 > logs/w5.log 2>&1 &
RUN_SUFFIX=_w6 $P run_tabular.py --modes family --targets active_reflective,sensing_intuitive_modnorm,sequential_global --methods majority,persistence,logreg,xgboost --seeds 5 > logs/w6.log 2>&1 &
wait
echo "PARALLEL TABULAR DONE"
