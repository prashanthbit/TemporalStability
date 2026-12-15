"""SHAP details for active_reflective. Re-creates exactly the explained model and
sample of run_shap.py (same seed, same 20,000 test instances), then reports
  * the all-class top-20 ranking (must reproduce results/shap_ranking_active_reflective.csv)
  * per-class rankings (Figure 3's beeswarm shows class 2 only)
  * the output scale (raw margin, checked by local accuracy against predict(margin))
  * the explainer settings (feature_perturbation, background)
and draws an all-class mean|SHAP| bar chart in greyscale.

Writes: results/revision1/details/r110_shap_top20_allclass.csv
        results/revision1/details/r110_shap_per_class_top20.csv
        results/revision1/details/r110_shap_settings.json
        results/revision1/details/fig_shap_bar_allclass_active_reflective.png

Run:  cd code && .venv/bin/python revision1/extract_r110_shap.py     (about 3-6 min)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from extract_common import RESULTS_DIR, SEED, dump_json, out
from dataset import load_task, standardise
from run_shap import SHAP_N, group_of

np.seterr(all="ignore")
TARGET = "active_reflective"
HATCH = {"own_lagged_index": "", "dimension_activity_types": "///",
         "assessment_timing": "...", "course_position": "xx", "other_activity_types": "\\\\",
         "static_covariates": "--", "volume_breadth": "++", "other_lagged_indices": "oo"}
FILL = {"own_lagged_index": "0.25", "dimension_activity_types": "0.55",
        "assessment_timing": "0.85", "course_position": "1.0", "other_activity_types": "0.7",
        "static_covariates": "0.9", "volume_breadth": "0.95", "other_lagged_indices": "0.4"}


def main():
    task = standardise(load_task(TARGET, mode="full"))
    tr, va, te = (task["split"] == s for s in ("train", "val", "test"))
    X, y, names = task["Xt"], task["y"], task["tab_names"]
    model = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          objective="multi:softmax", num_class=3, random_state=SEED,
                          n_jobs=-1, early_stopping_rounds=30, eval_metric="mlogloss")
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    f1 = f1_score(y[te], model.predict(X[te]), average="macro", zero_division=0)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(np.where(te)[0], size=min(SHAP_N, int(te.sum())), replace=False)
    Xe = X[pick]
    expl = shap.TreeExplainer(model)
    sv = np.asarray(expl.shap_values(Xe))                  # (n, features, classes)
    margin = model.predict(Xe, output_margin=True)
    recon = sv.sum(axis=1) + np.asarray(expl.expected_value)[None, :]
    max_err = float(np.abs(recon - margin).max())

    allc = np.abs(sv).mean(axis=(0, 2))
    rk = pd.DataFrame({"feature": names, "mean_abs_shap_allclass": allc,
                       "group": [group_of(c, TARGET) for c in names]})
    for c in range(3):
        rk[f"mean_abs_shap_class{c}"] = np.abs(sv[:, :, c]).mean(axis=0)
    rk["share_of_total_allclass"] = rk.mean_abs_shap_allclass / rk.mean_abs_shap_allclass.sum()
    rk = rk.sort_values("mean_abs_shap_allclass", ascending=False).reset_index(drop=True)
    rk.insert(0, "rank_allclass", np.arange(1, len(rk) + 1))
    for c in range(3):
        rk[f"rank_class{c}"] = rk[f"mean_abs_shap_class{c}"].rank(ascending=False,
                                                                  method="first").astype(int)
    ref = pd.read_csv(RESULTS_DIR / f"shap_ranking_{TARGET}.csv")
    agree_top20 = rk.feature.head(20).tolist() == ref.feature.head(20).tolist()
    max_abs_diff_ref = float(np.abs(rk.set_index("feature").mean_abs_shap_allclass -
                                    ref.set_index("feature").mean_abs_shap).max())
    rk.head(20).to_csv(out("r110_shap_top20_allclass.csv"), index=False)
    pcs = []
    for c in range(3):
        s = rk.sort_values(f"mean_abs_shap_class{c}", ascending=False).head(20)
        pcs.append(pd.DataFrame({"class": c, "rank": np.arange(1, 21),
                                 "feature": s.feature.values,
                                 "mean_abs_shap": s[f"mean_abs_shap_class{c}"].values,
                                 "group": s.group.values}))
    pd.concat(pcs).to_csv(out("r110_shap_per_class_top20.csv"), index=False)
    grp = rk.groupby("group")[["mean_abs_shap_allclass", "mean_abs_shap_class0",
                               "mean_abs_shap_class1", "mean_abs_shap_class2"]].sum()
    grp = (grp / grp.sum()).round(4)

    # bar chart, greyscale, top 20 all-class
    top = rk.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for i, r in enumerate(top.itertuples()):
        ax.barh(i, r.mean_abs_shap_allclass, color=FILL.get(r.group, "0.8"),
                edgecolor="black", linewidth=0.7, hatch=HATCH.get(r.group, ""))
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.feature, fontsize=8)
    ax.set_xlabel("mean |SHAP| over 20,000 test instances and all 3 classes\n"
                  "(raw margin units of the XGBoost softmax)")
    from matplotlib.patches import Patch
    seen = list(dict.fromkeys(top.group[::-1]))
    ax.legend(handles=[Patch(facecolor=FILL[g], edgecolor="black", hatch=HATCH[g],
                             label=g.replace("_", " ")) for g in seen],
              fontsize=7.5, loc="lower right", frameon=True)
    ax.set_title("active_reflective, gradient-boosted model\n"
                 "top 20 features, all classes", fontsize=10)
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out("fig_shap_bar_allclass_active_reflective.png"), dpi=300)
    plt.close(fig)

    S = dict(test_macro_f1_of_refit=float(f1),
             recorded_in_shap_summary=0.6359870999246097,
             shap_version=shap.__version__, xgboost_version=xgboost.__version__,
             n_explained=int(len(pick)), explainer="shap.TreeExplainer(model) defaults",
             feature_perturbation=str(getattr(expl, "feature_perturbation", "n/a")),
             model_output=str(getattr(expl, "model_output", "n/a")),
             background_data=("none (tree_path_dependent: expectations taken over the "
                              "training cover stored in the trees)"
                              if getattr(expl, "data", None) is None else "supplied"),
             expected_value_per_class=np.asarray(expl.expected_value).tolist(),
             local_accuracy_max_abs_error_vs_output_margin=max_err,
             shap_array_shape=list(sv.shape),
             top20_identical_to_results_ranking=agree_top20,
             max_abs_diff_vs_results_ranking=max_abs_diff_ref,
             group_shares_allclass_and_by_class=grp.to_dict(),
             beeswarm_class="class 2 (sv[:, :, 2]) in run_shap.py",
             table5_aggregation="sum over the features in a group of mean_{n,classes}"
                                "|SHAP|, divided by the sum over all features")
    dump_json(S, "r110_shap_settings.json")
    pd.set_option("display.width", 250)
    print(rk.head(20).round(4).to_string(index=False))
    print(grp)
    print(S)


if __name__ == "__main__":
    main()
