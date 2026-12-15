"""Canonical mapping-robustness runs, label-shuffle nulls and the prefix-cohort check.

Reuses run_mapping_robustness.run_cell unchanged (same labels, cut rule, seeds, XGBoost
and LSTM settings) but swaps in the fixed task builder (canon_common: float64
standardisation, constant-in-train columns removed, delta__week_norm removed) and writes
to code/results/revision1/canonical/robust/robust_runs_<shard>.csv.

--min-t K keeps only forecasting instances with t >= K in every split (train, val, test).
With the prefix cohort (>= 4 active weeks in weeks 0..7) and K = 8, the cohort filter uses
no week after the forecast origin.

Examples
  CANON_SHARD=map_A .venv/bin/python revision1/canon_robust.py --variants A_nazempour
  CANON_SHARD=null_w .venv/bin/python revision1/canon_robust.py --variants B_ours \
      --null within_learner --methods majority,persistence,xgboost --modes full
  CANON_SHARD=prefix .venv/bin/python revision1/canon_robust.py --variants B_ours \
      --indices active_reflective,sequential_global --suffix _prefix --min-t 8 \
      --methods majority,persistence,xgboost --modes full
"""
import argparse

import numpy as np

import canon_common as C
import run_mapping_robustness as RM
from mapping_variants import MODEL_INDICES, build_variants, weekly_frame

OUT = C.CANON / "robust"
OUT.mkdir(parents=True, exist_ok=True)
RM.OUT_CSV = OUT / f"robust_runs_{C.SHARD}.csv"
RM.standardise = C.standardise
_MIN_T = [0]


def _load(target, mode="full", window=8, labels=None, exclude_types=None, suffix=""):
    task = C.load_task(target, mode=mode, window=window, labels=labels,
                       exclude_types=exclude_types, suffix=suffix)
    if _MIN_T[0]:
        keep = task["rows"].t.to_numpy() >= _MIN_T[0]
        for k in ("Xs", "Xstat", "Xt", "y", "persist", "split"):
            task[k] = task[k][keep]
        task["rows"] = task["rows"][keep].reset_index(drop=True)
    return task


RM.load_task = _load

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all")
    ap.add_argument("--indices", default="")
    ap.add_argument("--modes", default="full,family_strict")
    ap.add_argument("--methods", default="majority,persistence,xgboost,lstm")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--min-t", type=int, default=0)
    ap.add_argument("--null", default="", choices=["", "within_learner", "global"])
    a = ap.parse_args()
    _MIN_T[0] = a.min_t
    variants, _ = build_variants(weekly_frame())
    vs = list(variants) if a.variants == "all" else a.variants.split(",")
    for v in vs:
        for i in (a.indices.split(",") if a.indices else MODEL_INDICES[v]):
            for mode in a.modes.split(","):
                tag = f"{v}+null_{a.null}" if a.null else v
                if a.min_t:
                    tag += f"+t>={a.min_t}"
                RM.run_cell(v, i, variants[v][i], mode, a.methods.split(","),
                            C.SEEDS[:a.seeds], suffix=a.suffix, permute=a.null or None,
                            epochs=a.epochs, label_tag=tag)
