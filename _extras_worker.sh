#!/bin/bash
# one worker: $1 variant  $2 index  $3 methods  $4 null("none"|within_learner|global)
# $5 dataset suffix ("none"|_prefix)   (used by run_robustness_extras.sh)
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
NULLARG=""; [ "$4" != "none" ] && NULLARG="--null $4"
SFXARG=""; TAG="$2"
if [ "$5" != "none" ]; then SFXARG="--suffix $5"; TAG="$2$5"; fi
[ "$4" != "none" ] && TAG="${TAG}_$4"
RUN_SUFFIX="_$TAG" $PY run_mapping_robustness.py --variants "$1" --indices "$2" \
    --modes full --methods "$3" --seeds 3 $NULLARG $SFXARG \
    >> "results/log_extras_$TAG.txt" 2>&1
