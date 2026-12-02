#!/bin/zsh
# Runs after run_all_tabular.sh and run_all_temporal.sh:
#  1. re-runs logistic regression with max_iter=2000 (the 400-iteration fits did not
#     converge; aggregate.py keeps the LAST run for each (target, mode, method, seed))
#  2. measures the O(n^2) clustering scaling limits
#  3. rebuilds every table, figure and significance test
set -e
cd "$(dirname "$0")"
./.venv/bin/python run_tabular.py --targets all --methods logreg --seeds 5
./.venv/bin/python run_tabular.py --modes family --targets active_reflective,sensing_intuitive_modnorm,sequential_global --methods logreg --seeds 5
./.venv/bin/python scaling_check.py
./.venv/bin/python aggregate.py
