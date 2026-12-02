#!/bin/bash
# (a) permutation nulls on the paper's own three indices and
# (b) the prefix-based (non-retrospective) cohort sensitivity.
#
# Nulls: "within_learner" shuffles a learner's own week-(t+1) labels among their own
# instances -- it destroys the temporal order but keeps the learner's marginal, so a
# model that only knows "what this learner usually does" still scores above majority.
# "global" shuffles labels across learners inside each side of the split: every method
# must fall to chance.
#
# ~25 min wall-clock with 4 workers on a 10-core laptop. Tabular and LSTM passes are
# separate processes (libomp vs torch OpenMP deadlock on macOS).
set -e
cd "$(dirname "$0")"
IDX=(active_reflective sensing_intuitive sequential_global)
for METHODS in "majority,persistence,xgboost" "lstm"; do
  for NULL in within_learner global; do
    printf 'B_ours %s '"$METHODS"' '"$NULL"' none\n' "${IDX[@]}" \
      | xargs -P "${WORKERS:-4}" -n 5 ./_extras_worker.sh
  done
done
for METHODS in "majority,persistence,xgboost" "lstm"; do
  printf 'B_ours %s '"$METHODS"' none _prefix\n' active_reflective sequential_global \
    | xargs -P "${WORKERS:-2}" -n 5 ./_extras_worker.sh
done
echo "done"
