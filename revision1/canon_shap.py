"""Canonical SHAP (RQ3) with fixes (a)+(b): same protocol as run_shap.py (XGBoost refit
with seed 20260928, exact TreeSHAP, tree_path_dependent, raw margin output, 20,000 test
instances drawn with rng seed 20260928), on the canonical task.

Writes (code/results/revision1/canonical/shap/):
  shap_ranking_<index>.csv     all features, mean|SHAP| over instances x classes and per class
  shap_groups_<index>.csv      Table 5 equivalent (group shares, all classes and per class)
  shap_summary.json            settings, test macro-F1 of the explained model, checks
  fig_shap_beeswarm_active_reflective_class<k>.png   (labelled with the class shown)
  fig_shap_bar_allclass_<index>.png

Run:  .venv/bin/python revision1/canon_shap.py      (about 15 min)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

import canon_common as C
from run_shap import RARE_TYPES, SHAP_N, base_name, group_of

OUT = C.CANON / "shap"
OUT.mkdir(parents=True, exist_ok=True)
T3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
CLASS_NAME = {0: "class 0 (pole-B side, lowest tertile)", 1: "class 1 (middle)",
              2: "class 2 (pole-A side, highest tertile)"}
HATCH = {"own_lagged_index": "", "dimension_activity_types": "///",
         "assessment_timing": "...", "course_position": "xx",
         "other_activity_types": "\\\\", "static_covariates": "--",
         "volume_breadth": "++", "other_lagged_indices": "oo", "other": ""}
FILL = {"own_lagged_index": "0.25", "dimension_activity_types": "0.55",
        "assessment_timing": "0.85", "course_position": "1.0",
        "other_activity_types": "0.7", "static_covariates": "0.9",
        "volume_breadth": "0.95", "other_lagged_indices": "0.4", "other": "0.6"}


def bar(rk, target):
    top = rk.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    for i, r in enumerate(top.itertuples()):
        ax.barh(i, r.mean_abs_shap, color=FILL.get(r.group, "0.8"), edgecolor="black",
                linewidth=0.7, hatch=HATCH.get(r.group, ""))
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.feature, fontsize=8)
    ax.set_xlabel("mean |SHAP| over 20,000 test instances and all 3 classes\n"
                  "(raw margin units of the XGBoost softmax)")
    seen = list(dict.fromkeys(top.group[::-1]))
    ax.legend(handles=[Patch(facecolor=FILL.get(g, "0.8"), edgecolor="black",
                             hatch=HATCH.get(g, ""), label=g.replace("_", " "))
                       for g in seen], fontsize=7.5, loc="lower right")
    ax.set_title(f"{target}, gradient-boosted model\ntop 20 features, all classes",
                 fontsize=10)
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_shap_bar_allclass_{target}.png", dpi=300)
    plt.close(fig)


def main():
    summary = {}
    for target in T3:
        task = C.standardise(C.load_task(target, mode="full"))
        s = task["split"]
        tr, va, te = s == "train", s == "val", s == "test"
        X, y, names = task["Xt"], task["y"], task["tab_names"]
        model = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                              objective="multi:softmax", num_class=3,
                              random_state=C.SEED, n_jobs=-1, early_stopping_rounds=30,
                              eval_metric="mlogloss")
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        f1 = f1_score(y[te], model.predict(X[te]), average="macro", zero_division=0)
        rng = np.random.default_rng(C.SEED)
        pick = rng.choice(np.where(te)[0], size=min(SHAP_N, int(te.sum())), replace=False)
        Xe = X[pick]
        expl = shap.TreeExplainer(model)
        sv = np.asarray(expl.shap_values(Xe))
        err = float(np.abs(sv.sum(1) + np.asarray(expl.expected_value)[None, :] -
                           model.predict(Xe, output_margin=True)).max())
        rk = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=(0, 2)),
                           "group": [group_of(c, target) for c in names]})
        for k in range(3):
            rk[f"mean_abs_shap_class{k}"] = np.abs(sv[:, :, k]).mean(0)
        rk["rare_type_artefact"] = [base_name(c)[1].startswith("clicks_") and
                                    base_name(c)[1][7:] in RARE_TYPES for c in names]
        rk["share_of_total"] = rk.mean_abs_shap / rk.mean_abs_shap.sum()
        rk = rk.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        rk.insert(0, "rank", np.arange(1, len(rk) + 1))
        rk.to_csv(OUT / f"shap_ranking_{target}.csv", index=False)
        cols = ["mean_abs_shap"] + [f"mean_abs_shap_class{k}" for k in range(3)]
        g = rk.groupby("group")[cols].sum()
        g = g / g.sum()
        g2 = rk[~rk.rare_type_artefact].groupby("group").mean_abs_shap.sum()
        g["share_excl_rare_type_artefacts"] = g2 / g2.sum()
        g = g.rename(columns={"mean_abs_shap": "share_allclass"}).sort_values(
            "share_allclass", ascending=False).reset_index()
        g.to_csv(OUT / f"shap_groups_{target}.csv", index=False)
        bar(rk, target)
        if target == "active_reflective":
            for k in range(3):
                plt.figure()
                shap.summary_plot(sv[:, :, k], Xe, feature_names=names, max_display=15,
                                  show=False, cmap="Greys")
                plt.title(f"active_reflective, gradient-boosted model\nSHAP for "
                          f"{CLASS_NAME[k]}; x = raw margin, colour = z-scored value",
                          fontsize=9)
                plt.savefig(OUT / f"fig_shap_beeswarm_active_reflective_class{k}.png",
                            dpi=300, bbox_inches="tight")
                plt.close("all")
        summary[target] = dict(
            test_macro_f1_of_explained_model=float(f1), n_explained=int(len(pick)),
            n_features=len(names), best_iteration=int(model.best_iteration),
            local_accuracy_max_abs_error=err,
            expected_value=np.asarray(expl.expected_value).tolist(),
            feature_perturbation=str(expl.feature_perturbation),
            model_output=str(expl.model_output),
            std_log=task["std_log"],
            top10=rk.head(10)[["feature", "group", "share_of_total"]].to_dict("records"),
            group_shares=dict(zip(g.group, g.share_allclass)))
        print(target, f1, g[["group", "share_allclass"]].to_string(index=False), flush=True)
    summary["_protocol"] = ("shap.TreeExplainer(model) defaults: tree_path_dependent, no "
                            "background data, raw margin output (softmax logits); feature "
                            "score = mean |SHAP| over 20,000 test instances and the 3 "
                            "classes; group share = sum over the group / sum over all")
    with open(OUT / "shap_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
