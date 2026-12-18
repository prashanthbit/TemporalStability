#!/bin/bash
# one worker: $1 variant, $2 index, $3 comma-separated methods  (used by run_mapping_robustness.sh)
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
RUN_SUFFIX="_$2" $PY run_mapping_robustness.py --variants "$1" --indices "$2" \
    --modes full,family_strict --methods "$3" --seeds 3 >> "results/log_mapping_$2.txt" 2>&1
