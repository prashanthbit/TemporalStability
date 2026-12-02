"""Evidence for restricting `sensing_intuitive` to DDD/FFF/GGG.

The canonical target excludes the other modules by construction, so this script keeps the
evidence visible: per module it reports how much quiz-type material exists, how many
week-t+1 indices sit exactly on a pole, and what the label distribution would have been.
Module AAA has no quiz/externalquiz/questionnaire material at all, so every instance is
class 0 and every method - majority included - scores macro-F1 = 1.000 there.

Run:  python sensing_module_evidence.py
Out:  results/sensing_module_evidence.csv
"""
import numpy as np
import pandas as pd

from config import PROC_DIR, RESULTS_DIR
from dataset import TARGET_MODULES
from label_design import INDICES

POLE_A = INDICES["sensing_intuitive"]["pole_a"]
POLE_B = INDICES["sensing_intuitive"]["pole_b"]

if __name__ == "__main__":
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    inv = pd.read_parquet(PROC_DIR / "site_inventory.parquet")
    w = pd.read_parquet(PROC_DIR / "weekly_activity.parquet")
    rows = []
    for m, sub in r.groupby("code_module"):
        y = sub.y_sensing_intuitive.dropna()
        sites_a = int(inv[(inv.code_module == m) &
                          (inv.activity_type.isin(POLE_A))].n_sites.sum())
        sites_b = int(inv[(inv.code_module == m) &
                          (inv.activity_type.isin(POLE_B))].n_sites.sum())
        wm = w[w.code_module == m]
        rows.append(dict(
            code_module=m, in_canonical_target=m in TARGET_MODULES["sensing_intuitive"],
            n_instances_with_index=int(len(y)),
            pole_a_sites=sites_a, pole_b_sites=sites_b,
            pole_a_clicks=int(wm[[f"clicks_{t}" for t in POLE_A]].to_numpy().sum()),
            pole_b_clicks=int(wm[[f"clicks_{t}" for t in POLE_B]].to_numpy().sum()),
            share_index_at_pole_b_minus1=float((y == -1).mean()),
            share_index_at_pole_a_plus1=float((y == 1).mean()),
            share_index_strictly_between=float(((y > -1) & (y < 1)).mean()),
            index_sd=float(y.std())))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sensing_module_evidence.csv", index=False)
    print(df.to_string(index=False))
