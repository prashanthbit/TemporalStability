#!/bin/zsh
# Canonical revision-1 runs. Reads revision1/canon_jobs.txt ("<shard> <script + args>"),
# runs WORKERS jobs at a time (default 3), each in its own process (tabular and torch never
# share a process: macOS libomp/torch deadlock). Logs: results/revision1/canonical/logs/.
# The clustering-cost measurement runs alone afterwards (it needs free RAM for timing).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${THREADS:-3} OPENBLAS_NUM_THREADS=${THREADS:-3} \
       VECLIB_MAXIMUM_THREADS=${THREADS:-3} LOKY_MAX_CPU_COUNT=${THREADS:-3} PYTHONWARNINGS=ignore
L=results/revision1/canonical/logs; mkdir -p $L
grep -v '^\s*$' ${JOBS:-revision1/canon_jobs.txt} | xargs -P ${WORKERS:-3} -L 1 zsh -c \
  'CANON_SHARD=$0 ${PY:-./.venv/bin/python} "$@" > results/revision1/canonical/logs/$0.log 2>&1; echo "$0 exit=$?"'
if [ -z "$SKIP_CLUSTER" ]; then
  ${PY:-./.venv/bin/python} revision1/canon_cluster_cost.py > $L/cluster_cost.log 2>&1; echo "cluster_cost exit=$?"
fi
echo ALL_DONE
