#!/bin/zsh
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p logs
P=./.venv/bin/python
for t in active_reflective sensing_intuitive_modnorm sequential_global; do
  RUN_SUFFIX=_s_$t $P run_tabular.py --modes family_strict --targets $t --methods logreg,xgboost --seeds 5 > logs/s_$t.log 2>&1 &
done
wait
RUN_SUFFIX=_st $P run_temporal.py --modes family_strict --targets active_reflective,sensing_intuitive_modnorm,sequential_global --models lstm --seeds 5 --epochs 15 > logs/st.log 2>&1
echo STRICT_DONE
