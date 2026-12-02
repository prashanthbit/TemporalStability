#!/bin/zsh
# Full temporal run: LSTM + Transformer, 5 seeds, all targets, plus the family ablation.
set -e
cd "$(dirname "$0")"
./.venv/bin/python run_temporal.py --targets all --models lstm,transformer --seeds 5 --epochs 15
./.venv/bin/python run_temporal.py --modes family --targets active_reflective,sensing_intuitive_modnorm,sequential_global --models lstm --seeds 5 --epochs 15
