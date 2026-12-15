"""Build results/revision1/canonical/CANONICAL.md from the canonical result files only.
Every number in the document is read from a file written by the canon_* scripts (or, for
the old-vs-new comparison, from the submitted results/table_main.csv and block_scores.csv).

Run:  .venv/bin/python revision1/canon_build_doc.py
"""
import json

import numpy as np
import pandas as pd

import canon_common as C
from canon_analyse import LABEL, ORDER

O = C.CANON
T4 = ["active_reflective", "sensing_intuitive", "sequential_global", "visual_verbal"]


def md(df, nd=4):
    return df.round(nd).to_markdown(index=False)


def section_table4(L):
    t = pd.read_csv(O / "table4_main.csv")
    old = pd.read_csv(C.RESULTS_DIR / "table_main.csv")
    old = old[old["mode"] == "full"][["target", "method", "macro_f1_mean"]].rename(
        columns={"macro_f1_mean": "submitted_macro_f1"})
    L += ["## 1. Table 4 (main forecasting table)\n",
          "Source: `table4_main.csv` (also `.md`, `.tex`). Test = 2014 presentations; mean "
          "± sd over seeds 20260928-20260932. `val` = validation macro-F1 (20% of 2013 "
          "learners) used for model selection.\n",
          (O / "table4_main.md").read_text().split("\n", 1)[1], "",
          "### 1a. Change against the submitted Table 4 (macro-F1 means)\n"]
    m = t.merge(old, on=["target", "method"], how="left")
    m["change"] = m.macro_f1_mean - m.submitted_macro_f1
    L += [md(m[["target", "method", "submitted_macro_f1", "macro_f1_mean", "change",
                "n_seeds"]]), ""]
    return t


def section_blocks(L):
    b = pd.read_csv(O / "block_scores_seed_avg.csv")
    L += ["## 2. Per-block scores (module x presentation, seed-averaged macro-F1)\n",
          "Source: `block_scores_seed_avg.csv` (long form with every seed: "
          "`block_scores_long.csv`).\n", md(b, 3), ""]
    old = pd.read_csv(C.RESULTS_DIR / "block_scores.csv")
    old = old.groupby(["target", "block", "method"]).macro_f1.mean().rename("submitted")
    new = (pd.read_csv(O / "block_scores_long.csv")
           .groupby(["target", "block", "method"]).macro_f1.mean().rename("canonical"))
    g = pd.concat([old, new], axis=1).reset_index()
    g = g[g.block.str.startswith("GGG")]
    g["change"] = g.canonical - g.submitted
    g.to_csv(O / "ggg_blocks_old_vs_new.csv", index=False)
    L += ["### 2a. GGG blocks before/after the fix (`ggg_blocks_old_vs_new.csv`)\n",
          md(g, 3), ""]


def section_sig(L):
    s = pd.read_csv(O / "model_selection_val.csv")
    v = pd.read_csv(O / "tests_vs_persistence.csv")
    q = pd.read_csv(O / "tests_seq_vs_nonseq.csv")
    a = json.load(open(O / "analysis_summary.json"))
    cols = ["target", "model_a", "model_b", "n_blocks", "n_blocks_a_better",
            "block_weighted_mean_diff", "pooled_diff", "wilcoxon_W", "wilcoxon_p",
            "n_zero_diffs", "wilcoxon_method", "boot_mean_diff", "boot_ci_low",
            "boot_ci_high", "boot_p_two_sided"]
    L += ["## 3. Significance\n",
          f"Wilcoxon: {a['wilcoxon']}. scipy {a['scipy_version']}. Bootstrap: "
          f"{a['n_boot']} multinomial resamples of learners (id_student), rng seed "
          f"{a['bootstrap_seed']}, same resample weights for both methods, macro-F1 "
          "recomputed per resample and averaged over the 5 seeds; two-sided bootstrap p = "
          "2 x min(share <= 0, share >= 0). Smallest attainable exact two-sided p: "
          "11 blocks 0.000977, 6 blocks 0.03125.\n",
          "### 3a. Model selection on VALIDATION macro-F1 (`model_selection_val.csv`)\n",
          md(s), "",
          f"### 3b. Every model vs persistence, Holm over all {len(v)} comparisons "
          "(`tests_vs_persistence.csv`)\n",
          md(v[cols + ["wilcoxon_p_holm_all", "boot_p_holm_all"]]), "",
          "### 3c. Selected sequence vs selected non-sequence model, Holm over the 4 "
          "indices (`tests_seq_vs_nonseq.csv`)\n",
          md(q[cols + ["wilcoxon_p_holm_4targets", "boot_p_holm_4targets"]]), ""]


def section_subset(L):
    p = pd.read_csv(O / "persistence_subset.csv")
    pc = pd.read_csv(O / "per_class_pooled.csv")
    L += ["## 4. Persistence-defined subset and per-class scores\n",
          "Test rows where the week-t index is defined (persistence has something to "
          "copy); `macro_f1_complement` = the rows where it falls back to the training "
          "majority. Source: `persistence_subset.csv`.\n", md(p), "",
          "Per-class precision/recall/F1 (seed-averaged), visual_verbal "
          "(`per_class_pooled.csv` has all indices):\n",
          md(pc[pc.target == "visual_verbal"]), ""]


def section_ablation(L):
    L += ["## 5. Family ablations (`ablation_table.csv`, `ablation_excluded_columns.json`)\n",
          "`family` = partial (label's own activity types removed); `family_strict` = also "
          "every aggregate/lagged index that mixes activity families. Difference vs "
          "persistence: learner-clustered paired bootstrap, 2000 resamples, 95% CI.\n",
          (O / "ablation_table.md").read_text().split("\n", 2)[2], "",
          "Excluded weekly columns (each enters the tabular view as last/mean8/delta/"
          "cummean and the sequence view as one channel):\n"]
    ex = json.load(open(O / "ablation_excluded_columns.json"))
    for k, v in ex.items():
        L.append(f"- **{k}** ({len(v)}): {', '.join(v)}")
    L.append("")


def section_shap(L):
    d = O / "shap"
    sm = json.load(open(d / "shap_summary.json"))
    L += ["## 6. SHAP (XGBoost, seed 20260928, 20,000 test instances per index)\n",
          f"Protocol: {sm['_protocol']}.\n"]
    for tg in T4[:3]:
        s = sm[tg]
        g = pd.read_csv(d / f"shap_groups_{tg}.csv")
        r = pd.read_csv(d / f"shap_ranking_{tg}.csv")
        L += [f"### {tg}\n",
              f"Explained model test macro-F1 {s['test_macro_f1_of_explained_model']:.4f}; "
              f"{s['n_features']} features; best iteration {s['best_iteration']}; "
              f"local-accuracy max error {s['local_accuracy_max_abs_error']:.2e}; "
              f"output = {s['model_output']}, {s['feature_perturbation']}.\n",
              "Group shares (Table 5 equivalent; `shap_groups_" + tg + ".csv`):\n",
              md(g), "", "Top 20 features, all classes (`shap_ranking_" + tg + ".csv`):\n",
              md(r.head(20)[["rank", "feature", "group", "share_of_total",
                             "mean_abs_shap"]]), ""]
    L += ["Figures: `shap/fig_shap_beeswarm_active_reflective_class{0,1,2}.png` (one per "
          "class, the class is in the title), `shap/fig_shap_bar_allclass_<index>.png`.\n"]


def section_robust(L):
    d = O / "robust"
    L += ["## 7. Mapping robustness (10 indices; `robust/table_mapping_robustness.csv`)\n",
          "XGBoost, persistence, majority and LSTM, 3 seeds, full and family_strict "
          "inputs; ICC / change rates are label-only (`results/"
          "mapping_variants_reliability.csv`, unaffected by the fixes).\n",
          (d / "table_mapping_robustness.md").read_text().split("\n", 2)[2], "",
          "## 8. Label-shuffle nulls (`robust/nulls.csv`)\n",
          (d / "nulls.md").read_text().split("\n", 2)[2], "",
          "## 9. Prefix cohort, t >= 8 (`robust/prefix_check.csv`)\n",
          (d / "prefix_check.md").read_text().split("\n", 2)[2], ""]


def section_cluster(L):
    d = O / "cluster_cost"
    L += ["## 10. Clustering cost (`cluster_cost/`)\n"]
    if (d / "cluster_cost_timing.csv").exists():
        L += ["Fit time and memory on PCA-50 active_reflective training rows "
              "(`cluster_cost_timing.csv`; each fit in a fresh process; peak_rss = "
              "ru_maxrss of that process):\n", md(pd.read_csv(d / "cluster_cost_timing.csv")),
              ""]
    if (d / "cluster_cost_subsample_val.csv").exists():
        L += ["Validation macro-F1 vs clustering subsample / SVM size, seed 20260928 "
              "(`cluster_cost_subsample_val.csv`):\n",
              md(pd.read_csv(d / "cluster_cost_subsample_val.csv")), ""]


def main():
    L = ["# Canonical revision-1 results\n",
         "All numbers below are read from files in `code/results/revision1/canonical/` by "
         "`revision1/canon_build_doc.py`; nothing is typed by hand.\n",
         "## 0. What changed and how\n",
         "- Fix (a): standardisation statistics and arithmetic in float64, within module, "
         "train rows only. A column with train sd < 1e-6 over ALL train rows is dropped; a "
         "column with train sd < 1e-6 inside one module's train rows is set to 0 for that "
         "module (it carries no within-module information there). This removes the GGG "
         "artefact (stat__n_weeks_grid etc. constant in GGG-2013J). Values remain stored "
         "in float32. The static covariates given to the sequence models (Xstat) are "
         "unchanged (they were never standardised).",
         "- Fix (b): `delta__week_norm` removed from the tabular inputs (the sequence view "
         "has no delta channel).",
         "- Code: `revision1/canon_common.py` (fixes, output redirection), "
         "`canon_tabular.py`, `canon_temporal.py` (reuses `run_temporal.train_one`), "
         "`canon_shap.py`, `canon_robust.py` (reuses `run_mapping_robustness.run_cell`), "
         "`canon_cluster_cost.py`, `canon_analyse.py`, `canon_robust_tables.py`, "
         "`canon_figures.py`, `canon_build_doc.py`. Original scripts untouched.",
         "- Predictions: `data/processed/revision1/preds/<index>__<mode>__<method>__<seed>"
         "[__val].npy`. Runs: `results/revision1/canonical/runs/model_runs_<shard>.csv`.",
         ""]
    std = O / "std_log.json"
    if std.exists():
        s = json.load(open(std))
        L += ["Columns removed / zeroed by fix (a) (`std_log.json`):\n"]
        for k, v in s.items():
            L.append(f"- {k}: dropped globally {v['dropped_global']}; zeroed in GGG "
                     f"{len(v['zeroed_within_module'].get('GGG', []))} columns; max |z| on "
                     f"test {v['max_abs_z_test']:.1f}")
        L.append("")
    section_table4(L)
    section_blocks(L)
    section_sig(L)
    section_subset(L)
    section_ablation(L)
    section_shap(L)
    section_robust(L)
    section_cluster(L)
    L += ["## Figures\n",
          "- `fig2_macro_f1_persistence.png` (Figure 2; from `table4_main.csv`)",
          "- `fig1_stability_active_reflective.png` (Figure 1 revised; `fig1_summary.json`, "
          "`fig1_sampled_learners.csv`)", "",
          "## Rebuild\n",
          "```",
          "cd code && WORKERS=2 ./revision1/canon_run_all.sh && "
          ".venv/bin/python revision1/canon_analyse.py && "
          ".venv/bin/python revision1/canon_robust_tables.py && "
          ".venv/bin/python revision1/canon_figures.py && "
          ".venv/bin/python revision1/canon_build_doc.py",
          "```", "",
          "`canon_run_all.sh` runs every job in `revision1/canon_jobs.txt` (Table 4 models, "
          "ablations, SHAP, nulls, prefix, mapping robustness) WORKERS at a time, then "
          "`canon_cluster_cost.py` alone. Logs: `results/revision1/canonical/logs/`.", "",
          "Scheduling note: the jobs ran several at a time on a shared machine, so fit times in the run files are not comparable with the submitted fit times. Thread counts affect only speed and floating-point summation order at the last digits. The clustering-cost measurement was run alone.", ""]
    rt = O / "run_times.csv"
    if rt.exists():
        L += ["Wall-clock per job (`run_times.csv`):\n", md(pd.read_csv(rt), 1), ""]
    (O / "CANONICAL.md").write_text("\n".join(L) + "\n")
    print("wrote", O / "CANONICAL.md", len(L), "lines")


if __name__ == "__main__":
    main()
