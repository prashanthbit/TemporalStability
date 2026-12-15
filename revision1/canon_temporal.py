"""Canonical re-run of LSTM / Transformer with fixes (a)+(b): run_temporal.train_one is
reused unchanged (same architecture, optimiser, early stopping on validation macro-F1);
only the task it receives is built by canon_common.

Run:  CANON_SHARD=<name> .venv/bin/python revision1/canon_temporal.py \
          --targets active_reflective --models lstm,transformer --modes full
"""
import argparse
import time

import canon_common as C
from run_temporal import train_one

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--models", default="lstm,transformer")
    ap.add_argument("--modes", default="full")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    for mode in a.modes.split(","):
        for t in a.targets.split(","):
            task = C.standardise(C.load_task(t, mode=mode))
            s = task["split"]
            print(f"=== {t}[{mode}] train={(s == 'train').sum()} val={(s == 'val').sum()} "
                  f"test={(s == 'test').sum()} seq_features={task['Xs'].shape[2]}",
                  flush=True)
            for kind in a.models.split(","):
                for seed in C.SEEDS[:a.seeds]:
                    t0 = time.time()
                    p, bv = train_one(task, kind, seed, a.epochs)
                    C.record(task, kind, seed, p, time.time() - t0, val_macro_f1=bv,
                             notes=f"epochs_max={a.epochs};patience=3")
