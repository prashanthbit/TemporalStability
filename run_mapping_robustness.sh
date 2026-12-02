#!/bin/bash
# Full mapping-robustness grid: 4 label definitions x 10 indices x {full, family_strict}
# x {majority, persistence, xgboost, lstm} x 3 seeds.
#
# The tabular methods and the LSTM run in SEPARATE processes on purpose: xgboost links
# libomp and torch links its own OpenMP runtime, and calling both inside one process
# deadlocks on macOS (observed 2026-09-29: the worker sat at 0% CPU indefinitely).
#
# ~40 min wall-clock with 4 workers on a 10-core laptop, no GPU.
set -e
cd "$(dirname "$0")"
JOBS=(
  "A_nazempour naz_processing"
  "A_nazempour naz_perception"
  "A_nazempour naz_input"
  "B_ours active_reflective"
  "B_ours sensing_intuitive"
  "B_ours sequential_global"
  "C_datadriven dd_share_G1"
  "C_datadriven dd_share_G2"
  "C_datadriven dd_G1_vs_G2"
  "D_twopole consumption_vs_interaction"
)
for METHODS in "majority,persistence,xgboost" "lstm"; do
  printf '%s %s\n' "${JOBS[@]/%/ $METHODS}" \
    | xargs -P "${WORKERS:-4}" -n 3 ./_mapping_worker.sh
done
echo "done"
