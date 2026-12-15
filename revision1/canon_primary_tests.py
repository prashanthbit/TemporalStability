"""Primary hypothesis test of the revised manuscript: the validation-selected model
(XGBoost on every index, see model_selection_val.csv) against persistence, one exact
Wilcoxon per index, Holm-adjusted over the three indices. Reads tests_vs_persistence.csv;
writes canonical/tests_primary.csv.  Run from code/: .venv/bin/python revision1/canon_primary_tests.py
"""
from pathlib import Path
import pandas as pd

C = Path(__file__).resolve().parent.parent / "results" / "revision1" / "canonical"
IDX = ["active_reflective", "sensing_intuitive", "sequential_global"]
sel = pd.read_csv(C / "model_selection_val.csv")
sel = sel[(sel.kind == "non_sequence") & sel.target.isin(IDX)].set_index("target").selected
vp = pd.read_csv(C / "tests_vs_persistence.csv")
rows = pd.concat([vp[(vp.target == t) & (vp.model_a == sel[t])] for t in IDX]).copy()
p = rows.wilcoxon_p.to_numpy()
order = p.argsort()
adj, run = [0.0] * len(p), 0.0
for k, i in enumerate(order):
    run = max(run, min(1.0, (len(p) - k) * p[i]))
    adj[i] = run
rows["wilcoxon_p_holm_primary3"] = adj
cols = ["target", "model_a", "n_blocks", "n_blocks_a_better", "block_weighted_mean_diff",
        "pooled_diff", "wilcoxon_p", "wilcoxon_p_holm_primary3", "boot_mean_diff",
        "boot_ci_low", "boot_ci_high"]
rows[cols].to_csv(C / "tests_primary.csv", index=False)
print(rows[cols].round(4).to_string(index=False))
