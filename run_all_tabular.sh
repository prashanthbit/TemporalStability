#!/bin/zsh
# Full tabular run: baselines + clustering->SVM pipelines, 5 seeds, all targets.
set -e
cd "$(dirname "$0")"
./.venv/bin/python run_tabular.py --targets active_reflective,sensing_intuitive,sensing_intuitive_modnorm,sequential_global --methods all --seeds 5
./.venv/bin/python run_tabular.py --targets visual_verbal --methods majority,persistence,logreg,rf,xgboost --seeds 5
./.venv/bin/python run_tabular.py --modes family --targets active_reflective,sensing_intuitive_modnorm,sequential_global --methods majority,persistence,logreg,xgboost --seeds 5
