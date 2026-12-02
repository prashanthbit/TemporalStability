#!/bin/bash
# LSTM pass of the mapping-robustness grid (run after the tabular pass; separate process
# because xgboost's libomp and torch's OpenMP deadlock when used in one process on macOS).
set -e
cd "$(dirname "$0")"
JOBS=(
  "A_nazempour naz_processing" "A_nazempour naz_perception" "A_nazempour naz_input"
  "B_ours active_reflective" "B_ours sensing_intuitive" "B_ours sequential_global"
  "C_datadriven dd_share_G1" "C_datadriven dd_share_G2" "C_datadriven dd_G1_vs_G2"
  "D_twopole consumption_vs_interaction"
)
printf '%s lstm\n' "${JOBS[@]}" | xargs -P "${WORKERS:-4}" -n 3 ./_mapping_worker.sh
echo "done"
