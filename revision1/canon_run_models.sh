#!/bin/zsh
# Canonical revision-1 model runs (Table 4 + family ablations), fixes (a)+(b).
# Tabular and torch passes run in separate processes (macOS libomp/torch deadlock).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 PYTHONWARNINGS=ignore
P=${PY:-./.venv/bin/python}
L=results/revision1/canonical/logs
FAST=majority,persistence,logreg,rf,xgboost
SVM=kmeans_svm,fcm_svm,spectral_svm,dpc_svm
CANON_SHARD=ar_fast  $P revision1/canon_tabular.py --targets active_reflective --methods $FAST > $L/ar_fast.log 2>&1 & sleep 45
CANON_SHARD=ar_svm   $P revision1/canon_tabular.py --targets active_reflective --methods $SVM  > $L/ar_svm.log 2>&1 & sleep 45
CANON_SHARD=sg_fast  $P revision1/canon_tabular.py --targets sequential_global --methods $FAST > $L/sg_fast.log 2>&1 & sleep 45
CANON_SHARD=sg_svm   $P revision1/canon_tabular.py --targets sequential_global --methods $SVM  > $L/sg_svm.log 2>&1 & sleep 45
CANON_SHARD=si_all   $P revision1/canon_tabular.py --targets sensing_intuitive --methods all   > $L/si_all.log 2>&1 & sleep 45
CANON_SHARD=vv_fast  $P revision1/canon_tabular.py --targets visual_verbal --methods $FAST     > $L/vv_fast.log 2>&1 & sleep 45
CANON_SHARD=seq_full $P revision1/canon_temporal.py --targets active_reflective,sensing_intuitive,sequential_global,visual_verbal --models lstm,transformer > $L/seq_full.log 2>&1 & sleep 45
wait
CANON_SHARD=abl_tab  $P revision1/canon_tabular.py --modes family,family_strict --targets active_reflective,sensing_intuitive,sequential_global --methods majority,persistence,logreg,xgboost > $L/abl_tab.log 2>&1 & sleep 45
CANON_SHARD=abl_seq  $P revision1/canon_temporal.py --modes family,family_strict --targets active_reflective,sensing_intuitive,sequential_global --models lstm > $L/abl_seq.log 2>&1 & sleep 45
wait
echo MODELS_DONE
