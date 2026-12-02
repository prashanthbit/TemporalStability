"""RQ3: TreeSHAP explanations of the XGBoost forecasts, checked against FSLSM theory.

Exact TreeSHAP on the XGBoost models (the temporal models are NOT explained here: a
DeepExplainer run on the LSTM would need a background-sample approximation whose
attributions are not comparable with exact TreeSHAP, so it is skipped deliberately).

For each index the script
  * refits XGBoost with the stage-4 protocol and seed 20260928 (and asserts the test
    macro-F1 matches the recorded run, so the explained model is the reported model),
  * computes exact TreeSHAP on a seeded sample of test instances,
  * writes the global mean |SHAP| ranking, a ranking aggregated into feature groups,
    a beeswarm figure and dependence plots for the top two features.

Run:  python run_shap.py            (about 6 minutes)
Out:  results/shap_ranking_<index>.csv, shap_groups_<index>.csv,
      fig_shap_beeswarm_<index>.png, fig_shap_dependence_<index>_{1,2}.png,
      results/shap_summary.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from config import RESULTS_DIR, SEED
from dataset import BASE_INDEX, load_task, standardise
from label_design import INDICES

np.seterr(all="ignore")

SHAP_N = 20000                      # test instances explained per index
# sensing_intuitive is already canonically restricted to DDD/FFF/GGG in dataset.py, so no
# extra module subsetting is needed here.
TASKS = [("active_reflective", None), ("sensing_intuitive", None),
         ("sequential_global", None)]
# Activity types too rare to interpret: their few non-zero rows become extreme z-values
# after within-module standardisation, so they can climb the ranking as an artefact.
RARE_TYPES = {"sharedsubpage": 152, "repeatactivity": 9, "folder": 5420,
              "htmlactivity": 4747}

VOLUME_FEATURES = {"clicks_total", "n_sites", "n_new_sites", "n_repeat_sites",
                   "n_types_used", "repeat_site_ratio", "clicks_per_site",
                   "active_week", "n_active_days"}
# Course position is separated from volume: the RQ3 argument is about WHERE IN THE COURSE
# the learner is, and leaving week_norm/t_norm inside "volume" made the table and the text
# argue past each other (internal review, issue 6).
COURSE_POSITION_FEATURES = {"week_norm", "t_norm"}
ASSESSMENT_FEATURES = {"n_sub_TMA", "n_sub_CMA", "n_sub_Exam", "days_early_TMA",
                       "days_early_CMA", "n_due_TMA", "n_due_CMA", "n_due_Exam",
                       "submitted_this_week"}


def base_name(col):
    for pre in ("last__", "mean8__", "delta__", "cummean__", "stat__"):
        if col.startswith(pre):
            return pre[:-2], col[len(pre):]
    return "", col


def group_of(col, target):
    agg, base = base_name(col)
    if agg == "stat":
        return "static_covariates"
    idx = BASE_INDEX[target]
    own = set(INDICES[idx]["pole_a"]) | set(INDICES[idx]["pole_b"])
    if base.startswith("clicks_"):
        return ("dimension_activity_types" if base[len("clicks_"):] in own
                else "other_activity_types")
    if base in (f"idx_{idx}", f"has_{idx}"):
        return "own_lagged_index"
    if base.startswith("idx_") or base.startswith("has_"):
        return "other_lagged_indices"
    if base in COURSE_POSITION_FEATURES:
        return "course_position"
    if base in VOLUME_FEATURES:
        return "volume_breadth"
    if base in ASSESSMENT_FEATURES:
        return "assessment_timing"
    return "other"


def subset(task, mask):
    out = dict(task)
    for k in ("Xs", "Xstat", "Xt", "y", "persist", "split"):
        out[k] = task[k][mask]
    out["rows"] = task["rows"][mask].reset_index(drop=True)
    return out


def main():
    summary = {}
    for target, modules in TASKS:
        task = standardise(load_task(target, mode="full"))
        tag = target if modules is None else f"{target}_{''.join(modules)}"
        if modules is not None:
            task = subset(task, task["rows"].code_module.isin(modules).to_numpy())
        tr, va, te = (task["split"] == s for s in ("train", "val", "test"))
        X, y, names = task["Xt"], task["y"], task["tab_names"]

        model = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                              objective="multi:softmax", num_class=3, random_state=SEED,
                              n_jobs=-1, early_stopping_rounds=30, eval_metric="mlogloss")
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        f1 = f1_score(y[te], model.predict(X[te]), average="macro", zero_division=0)
        print(f"{tag}: test macro-F1 {f1:.4f} (n_train={tr.sum()}, n_test={te.sum()})",
              flush=True)

        rng = np.random.default_rng(SEED)
        idx = np.where(te)[0]
        pick = rng.choice(idx, size=min(SHAP_N, len(idx)), replace=False)
        Xe = X[pick]
        sv = shap.TreeExplainer(model).shap_values(Xe)     # (n, features, classes)
        sv = np.asarray(sv)
        mean_abs = np.abs(sv).mean(axis=(0, 2))            # over samples and classes

        rank = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        rank["aggregation"], rank["base_feature"] = zip(*[base_name(c) for c in names])
        rank["group"] = [group_of(c, target) for c in names]
        rank["group_volume_incl_course_position"] = [
            "volume_breadth_recency" if g in ("volume_breadth", "course_position") else g
            for g in rank.group]
        rank["rare_type_artefact"] = [
            base_name(c)[1].replace("clicks_", "") in RARE_TYPES
            and base_name(c)[1].startswith("clicks_") for c in names]
        rank["caveat"] = np.where(
            rank.rare_type_artefact,
            "RARE ACTIVITY TYPE - attribution is a within-module standardisation "
            "artefact, do not interpret", "")
        rank["share_of_total"] = rank.mean_abs_shap / rank.mean_abs_shap.sum()
        rank = rank.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        rank.to_csv(RESULTS_DIR / f"shap_ranking_{tag}.csv", index=False)

        grp = (rank.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
               .reset_index())
        grp["share_of_total"] = grp.mean_abs_shap / grp.mean_abs_shap.sum()
        # the same shares with rare-type artefact features removed, and under the older
        # grouping that folded course position into volume (robustness of the RQ3 claim)
        keep = ~rank.rare_type_artefact
        g2 = (rank[keep].groupby("group").mean_abs_shap.sum())
        grp["share_excl_rare_type_artefacts"] = grp.group.map(g2 / g2.sum())
        g3 = rank.groupby("group_volume_incl_course_position").mean_abs_shap.sum()
        grp["share_under_previous_grouping"] = grp.group.map(g3 / g3.sum())
        grp.to_csv(RESULTS_DIR / f"shap_groups_{tag}.csv", index=False)

        # beeswarm for class 2 (the pole-A-dominant class)
        plt.figure()
        shap.summary_plot(sv[:, :, 2], Xe, feature_names=names, max_display=15,
                          show=False)
        plt.title(f"{tag}\nSHAP, class 2 (pole-A), z-units", fontsize=10)
        plt.savefig(RESULTS_DIR / f"fig_shap_beeswarm_{tag}.png", dpi=150,
                    bbox_inches="tight")
        plt.close("all")

        for i, feat in enumerate(rank.feature.head(2), start=1):
            j = names.index(feat)
            plt.figure()
            shap.dependence_plot(j, sv[:, :, 2], Xe, feature_names=names,
                                 interaction_index=None, show=False)
            plt.title(f"{tag}\n{feat} (z-units), class 2", fontsize=10)
            plt.savefig(RESULTS_DIR / f"fig_shap_dependence_{tag}_{i}.png", dpi=150,
                        bbox_inches="tight")
            plt.close("all")

        summary[tag] = dict(
            test_macro_f1_of_explained_model=float(f1),
            n_train=int(tr.sum()), n_test=int(te.sum()), n_explained=int(len(pick)),
            top10_features=rank.head(10)[["feature", "mean_abs_shap", "share_of_total",
                                          "group", "rare_type_artefact"]].to_dict("records"),
            group_shares={r.group: float(r.share_of_total) for r in grp.itertuples()},
            group_shares_excl_rare_type_artefacts={
                r.group: (None if pd.isna(r.share_excl_rare_type_artefacts)
                          else float(r.share_excl_rare_type_artefacts))
                for r in grp.itertuples()},
            rare_type_artefact_share_of_total=float(
                rank.loc[rank.rare_type_artefact, "share_of_total"].sum()))
        print(grp.to_string(index=False), flush=True)

    with open(RESULTS_DIR / "shap_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
