"""Worked example: the four lsaudit checks on the paper's OULAD task.

Run from the paper's code/ directory (it imports the paper's dataset module):

    python -m lsaudit.example_oulad            # ~3 min, no GPU
    python -m lsaudit.example_oulad --quick    # linear model only, ~40 s

It reproduces, from the library rather than from the paper's own scripts:
  * the grouped temporal split (2013 -> 2014, no learner on both sides);
  * the majority and persistence baselines on `active_reflective` and on the degenerate
    `visual_verbal` indicator;
  * the linear-probe R^2 of the label family against the disjoint features;
  * the strict feature-family ablation of a logistic-regression model;
  * the degeneracy verdict for both indicators.

Output: results/lsaudit_example_oulad.json
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from config import RESULTS_DIR
from dataset import MIXED_AGGREGATES, load_task, standardise
from label_design import INDICES
from lsaudit import (MajorityBaseline, PersistenceBaseline, degeneracy_report,
                     label_family_probe, scores, strict_family_ablation,
                     temporal_group_split)

TARGETS = ["active_reflective", "visual_verbal"]


def _family_columns(names, index_name):
    """Tabular column names built from the activity types that constitute the label."""
    types = set(INDICES[index_name]["pole_a"]) | set(INDICES[index_name]["pole_b"])
    fam = {f"clicks_{t}" for t in types} | {f"idx_{index_name}", f"has_{index_name}"}
    return [n for n in names if n.split("__", 1)[-1] in fam]


def _mixed_columns(names):
    mix = set(MIXED_AGGREGATES) | {f"idx_{i}" for i in INDICES} | \
          {f"has_{i}" for i in INDICES}
    return [n for n in names if n.split("__", 1)[-1] in mix]


def main(quick=False):
    out = {}
    for target in TARGETS:
        task = standardise(load_task(target, mode="full"))
        rows = task["rows"]
        names = task["tab_names"]
        X, y = task["Xt"], task["y"]

        # --- (iii) temporal split builder, rebuilt from the library
        split = temporal_group_split(rows.presentation_year, rows.id_student,
                                     train_values=[2013], test_values=[2014],
                                     val_frac=0.0, seed=0)
        tr, te = split == "train", split == "test"
        agree = float((np.where(task["split"] == "val", "train", task["split"])
                       == np.where(split == "drop", "drop", split)).mean())

        # --- (ii) baselines
        maj = MajorityBaseline().fit(y[tr])
        pers = PersistenceBaseline().fit(y[tr])
        base = dict(majority=scores(y[te], maj.predict(te.sum())),
                    persistence=scores(y[te], pers.predict(task["persist"][te])))

        # --- (i) leakage audit: linear probe + strict family ablation
        fam = _family_columns(names, target)
        mix = _mixed_columns(names)
        probe = label_family_probe(X, names, task["rows"][f"idx_{target}"].to_numpy(),
                                   tr, te, label_family=fam, mixed_aggregates=mix)

        def fp(Xtr, ytr, Xte):
            return LogisticRegression(max_iter=2000, n_jobs=-1,
                                      random_state=0).fit(Xtr, ytr).predict(Xte)

        abl = None if quick and target != TARGETS[0] else strict_family_ablation(
            fp, X, names, y, tr, te, label_family=fam, mixed_aggregates=mix)
        if abl:
            abl = {k: (v if not isinstance(v, dict)
                       else {kk: vv for kk, vv in v.items() if kk != "dropped"})
                   for k, v in abl.items()}

        # --- (iv) degeneracy detector
        deg = degeneracy_report(y[tr], y[te], previous_label_test=task["persist"][te])

        out[target] = dict(
            n_train=int(tr.sum()), n_test=int(te.sum()), n_features=int(X.shape[1]),
            split_agreement_with_paper_pipeline=agree,
            n_label_family_columns=len(fam), n_mixed_aggregate_columns=len(mix),
            baselines=base, probe_r2={k: v["r2"] for k, v in probe.items()},
            strict_family_ablation=abl, degeneracy=deg)
        print(f"\n### {target}")
        print(json.dumps(out[target], indent=1, default=str))

    with open(RESULTS_DIR / "lsaudit_example_oulad.json", "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(quick=a.quick)
