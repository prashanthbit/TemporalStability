#!/bin/zsh
# Re-runs every method on the CANONICAL sensing_intuitive target (DDD/FFF/GGG, trained and
# evaluated on those modules), including both feature-family ablations, which had never
# been run on this target. Shard suffixes start with _z so they sort after the older ones.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
P=./.venv/bin/python
T=sensing_intuitive
RUN_SUFFIX=_z1 $P run_tabular.py --targets $T --methods majority,persistence,logreg,rf,xgboost --seeds 5 > logs/z1.log 2>&1 &
RUN_SUFFIX=_z2 $P run_tabular.py --targets $T --methods kmeans_svm,fcm_svm --seeds 5 > logs/z2.log 2>&1 &
RUN_SUFFIX=_z3 $P run_tabular.py --targets $T --methods spectral_svm,dpc_svm --seeds 5 > logs/z3.log 2>&1 &
RUN_SUFFIX=_z4 $P run_tabular.py --modes family --targets $T --methods majority,persistence,logreg,xgboost --seeds 5 > logs/z4.log 2>&1 &
RUN_SUFFIX=_z5 $P run_tabular.py --modes family_strict --targets $T --methods logreg,xgboost --seeds 5 > logs/z5.log 2>&1 &
RUN_SUFFIX=_z6 $P run_temporal.py --targets $T --models lstm,transformer --seeds 5 --epochs 15 > logs/z6.log 2>&1 &
wait
RUN_SUFFIX=_z7 $P run_temporal.py --modes family,family_strict --targets $T --models lstm --seeds 5 --epochs 15 > logs/z7.log 2>&1
echo SENSING_CANONICAL_DONE
