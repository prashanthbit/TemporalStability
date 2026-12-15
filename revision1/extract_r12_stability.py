"""Reconcile Figure 1 (transition matrix, 281,561 pairs, 61.2% stay) with Table 3
(373,442 pairs, 39.2% change), and redraw Figure 1 with the cut points and with lines
broken at undefined weeks.

Reads : data/processed/weekly_labels.parquet      (Table 3 source, label_design.py)
        data/processed/model_instances.parquet    (Figure 1 panel b source, figures.py)
        data/processed/model_student_presentations.parquet
        results/label_change_rates.csv, results/transition_summary.csv,
        results/label_design_summary.json, results/dataset_log.json
Writes: results/revision1/details/r12_pair_definitions.csv
        results/revision1/details/r12_bridge.csv
        results/revision1/details/r12_sampled_learners.csv
        results/revision1/details/r12_summary.json
        results/revision1/details/fig_stability_active_reflective_rev.png

Run:  cd code && .venv/bin/python revision1/extract_r12_stability.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extract_common import KEY, PROC_DIR, RESULTS_DIR, SEED, dump_json, out

TARGET = "active_reflective"
N_TRAJ = 12            # as figures.py
DPI = 300


def cut(s, c):
    return pd.cut(s, bins=[-np.inf, c[0], c[1], np.inf], labels=[0, 1, 2]).astype(float)


def pair_stats(cur, nxt):
    m = cur.notna() & nxt.notna()
    n = int(m.sum())
    stay = float((cur[m] == nxt[m]).mean())
    return n, stay


def draw(traj, ds_cuts, P, fig_n, fig_stay, fname, poolnote):
    fig = plt.figure(figsize=(12, 4.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.28)
    inner = outer[0].subgridspec(3, 4, hspace=0.12, wspace=0.10)
    for i, (w, v) in enumerate(traj):
        ax = fig.add_subplot(inner[i // 4, i % 4])
        for c in ds_cuts:
            ax.axhline(c, color="0.35", linestyle=(0, (4, 2)), linewidth=0.8)
        # break the line wherever a week is undefined (no click in either pole)
        brk = np.where(np.diff(w) > 1)[0] + 1
        for sw, sv in zip(np.split(w, brk), np.split(v, brk)):
            ax.plot(sw, sv, color="black", linewidth=1.0, marker="o", markersize=2.0)
        ax.set_ylim(-1.12, 1.12); ax.set_xlim(-1, 39)
        ax.tick_params(labelsize=7)
        if i % 4:
            ax.set_yticklabels([])
        else:
            ax.set_yticks([-1, 0, 1])
        if i // 4 < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xticks([0, 15, 30])
    fig.text(0.02, 0.5, "weekly active–reflective index  (−1 = pole B, +1 = pole A)",
             rotation=90, va="center", fontsize=9)
    fig.text(0.36, 0.015, "course week (gaps = weeks with no click in either pole)",
             ha="center", fontsize=9)
    fig.text(0.36, 0.96, f"(a) {N_TRAJ} {poolnote}; dashed lines = class cut points "
             f"{ds_cuts[0]:.3f} and {ds_cuts[1]:.3f}", ha="center", fontsize=9.5)
    ax = fig.add_subplot(outer[1])
    im = ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
    for a in range(3):
        for b in range(3):
            ax.text(b, a, f"{P[a, b]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if P[a, b] > 0.55 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([f"class {c}" for c in range(3)])
    ax.set_yticklabels([f"class {c}" for c in range(3)])
    ax.set_xlabel("class in week t+1"); ax.set_ylabel("class in week t")
    ax.set_title(f"(b) adjacent-week transitions, n = {fig_n:,}\n"
                 f"{fig_stay * 100:.1f}% stay in the same class", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised probability")
    fig.suptitle("active–reflective: the weekly indicator is not a stable trait",
                 fontsize=11, y=1.02)
    fig.savefig(out(fname), dpi=DPI,
                bbox_inches="tight")
    plt.close(fig)



def main():
    ld_cuts = json.load(open(RESULTS_DIR / "label_design_summary.json"))[
        "tertile_cuts_from_2013"][TARGET]
    ds_cuts = json.load(open(RESULTS_DIR / "dataset_log.json"))[
        "empirical_quantile_cuts_train_only"][TARGET]

    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet").sort_values(KEY + ["week"])
    lab = lab.reset_index(drop=True)
    g = lab.groupby(KEY, observed=True)
    msp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")
    in_model = lab.set_index(KEY).index.isin(msp.set_index(KEY).index)
    lab["in_model_cohort"] = in_model

    idx = lab[f"idx_{TARGET}"]
    nxt_idx = g[f"idx_{TARGET}"].shift(-1)
    nxt_week = g.week.shift(-1)
    # weekly_labels is a DENSE grid, so shift(-1) is always the next calendar week
    assert ((nxt_week.dropna() - lab.loc[nxt_week.notna(), "week"]) == 1).all()

    rows = []

    def add(name, mask, cuts, cutname):
        c0 = cut(idx.where(mask), cuts)
        c1 = cut(nxt_idx.where(mask), cuts)
        n, stay = pair_stats(c0, c1)
        mm = c0.notna() & c1.notna()
        rows.append(dict(definition=name, cut_points=cutname, cut_low=cuts[0],
                         cut_high=cuts[1], n_pairs=n, share_stay=stay,
                         share_change=1 - stay,
                         n_student_presentations=int(lab.loc[mm, KEY].drop_duplicates()
                                                     .shape[0]),
                         pairs_2013=int((mm & (lab.year == 2013)).sum()),
                         pairs_2014=int((mm & (lab.year == 2014)).sum())))

    allrows = pd.Series(True, index=lab.index)
    six = lab.code_module.isin(["AAA", "BBB", "DDD", "EEE", "FFF", "GGG"])
    # A. Table 3 exactly as label_design.py computes it
    add("T3: all 32,593 student-presentations, 7 modules, 2013+2014, every week t>=0",
        allrows, ld_cuts, "label_design (2013 weekly rows, all modules)")
    # bridge steps
    add("B1: as T3 but modelling cohort only (19,384 sp)", in_model, ld_cuts,
        "label_design")
    add("B2: modelling cohort, t>=3 (MIN_T)", in_model & (lab.week >= 3), ld_cuts,
        "label_design")
    add("B3: modelling cohort, t>=3, modelling cut points", in_model & (lab.week >= 3),
        ds_cuts, "dataset.py (train split rows of the modelling cohort)")
    add("B0: T3 with modelling cut points (all OULAD)", allrows, ds_cuts, "dataset.py")
    add("B0b: six shared modules, all sp, label_design cuts", six, ld_cuts,
        "label_design")
    bridge = pd.DataFrame(rows)

    # F. Figure 1 panel (b) exactly as figures.transition_matrix computes it
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    d = r[[f"persist_{TARGET}", f"cls_{TARGET}", "split", "t", "presentation_year"]]
    dd = d.dropna(subset=[f"persist_{TARGET}", f"cls_{TARGET}"])
    fig_n = int(len(dd))
    fig_stay = float((dd[f"persist_{TARGET}"] == dd[f"cls_{TARGET}"]).mean())
    by_split = dd.groupby("split").size().to_dict()
    labelled = d[f"cls_{TARGET}"].notna()
    undefined_t = int((labelled & d[f"persist_{TARGET}"].isna()).sum())

    lcr = pd.read_csv(RESULTS_DIR / "label_change_rates.csv").set_index("index")
    ts = pd.read_csv(RESULTS_DIR / "transition_summary.csv").set_index("index")
    assert rows[0]["n_pairs"] == int(lcr.loc[TARGET, "n_pairs"])
    assert abs(rows[0]["share_change"] - lcr.loc[TARGET, "share_pairs_class_changed"]) < 1e-9
    assert fig_n == int(ts.loc[TARGET, "n_transitions"])
    assert abs(fig_stay - ts.loc[TARGET, "share_staying"]) < 1e-9
    assert abs(bridge.iloc[3].n_pairs - fig_n) == 0, (bridge.iloc[3].n_pairs, fig_n)

    defs = pd.DataFrame([
        dict(element="Table 3 (label_change_rates.csv)", source_file="weekly_labels.parquet",
             producing_command="python label_design.py",
             cohort="all 32,593 OULAD student-presentations, 7 modules incl. CCC, no "
                    ">=8-active-week filter, no cross-year de-duplication",
             years="2013 and 2014 pooled", splits="n/a (descriptive)",
             pair_rule="(week t, week t+1) consecutive CALENDAR weeks of the dense grid, "
                       "both weeks with a defined index (>=1 click in either pole); "
                       "every t>=0",
             cut_points=f"{ld_cuts[0]:.4f}, {ld_cuts[1]:.4f} (1/3, 2/3 quantiles of all "
                        "defined 2013 weekly index values, all modules)",
             n_pairs=rows[0]["n_pairs"], share_change=rows[0]["share_change"]),
        dict(element="Figure 1(b) (transition_summary.csv)",
             source_file="model_instances.parquet", producing_command="python figures.py",
             cohort="modelling cohort: 6 shared modules, >=8 active weeks, 2014 rows of "
                    "learners also present in 2013 dropped (19,384 sp)",
             years="2013 and 2014 pooled",
             splits=f"train+val+test pooled ({by_split})",
             pair_rule="(week t, week t+1) consecutive CALENDAR weeks, t>=3 (MIN_T), both "
                       "weeks with a defined index",
             cut_points=f"{ds_cuts[0]:.4f}, {ds_cuts[1]:.4f} (1/3, 2/3 quantiles of the "
                        "week-t+1 index over TRAIN-split instances)",
             n_pairs=fig_n, share_change=1 - fig_stay),
    ])
    defs.to_csv(out("r12_pair_definitions.csv"), index=False)
    bridge.to_csv(out("r12_bridge.csv"), index=False)

    # ------------------------------------------------ redraw Figure 1 (same learners)
    rng = np.random.default_rng(SEED)          # figures.py: first draw is for this index
    col = f"idx_{TARGET}"
    lab2 = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    lab2 = lab2[lab2[col].notna()]
    n = lab2.groupby(KEY)[col].size()
    pool = n[n >= 15].index
    pick = [pool[i] for i in rng.choice(len(pool), size=N_TRAJ, replace=False)]
    msp_idx = set(map(tuple, msp[KEY].itertuples(index=False)))
    samp = []
    traj = []
    for k in pick:
        s = lab2[(lab2.code_module == k[0]) & (lab2.code_presentation == k[1]) &
                 (lab2.id_student == k[2])].sort_values("week")
        wk = s.week.to_numpy()
        v = s[col].to_numpy()
        gaps = int((np.diff(wk) > 1).sum())
        traj.append((wk, v))
        cls = cut(pd.Series(v), ds_cuts).to_numpy()
        samp.append(dict(code_module=k[0], code_presentation=k[1], id_student=int(k[2]),
                         n_defined_weeks=len(wk), first_week=int(wk.min()),
                         last_week=int(wk.max()), n_gaps_bridged_in_original=gaps,
                         n_class_changes_adjacent=int(sum(
                             1 for i in range(len(wk) - 1)
                             if wk[i + 1] == wk[i] + 1 and cls[i] != cls[i + 1])),
                         in_modelling_cohort=k in msp_idx))
    samp = pd.DataFrame(samp)
    samp.to_csv(out("r12_sampled_learners.csv"), index=False)

    M = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            M[a, b] = ((dd[f"persist_{TARGET}"] == a) & (dd[f"cls_{TARGET}"] == b)).sum()
    P = M / M.sum(axis=1, keepdims=True)

    draw(traj, ds_cuts, P, fig_n, fig_stay, "fig_stability_active_reflective_rev.png",
         "sampled learners (all OULAD, as submitted)")
    # alternative: trajectories drawn from the modelling cohort only, so that panel (a)
    # and panel (b) describe the same learners
    rng2 = np.random.default_rng(SEED)
    lab3 = lab2.merge(msp[KEY], on=KEY, how="inner")
    n3 = lab3.groupby(KEY)[col].size()
    pool3 = n3[n3 >= 15].index
    pick3 = [pool3[i] for i in rng2.choice(len(pool3), size=N_TRAJ, replace=False)]
    traj3 = []
    for k in pick3:
        s3 = lab3[(lab3.code_module == k[0]) & (lab3.code_presentation == k[1]) &
                  (lab3.id_student == k[2])].sort_values("week")
        traj3.append((s3.week.to_numpy(), s3[col].to_numpy()))
    draw(traj3, ds_cuts, P, fig_n, fig_stay,
         "fig_stability_active_reflective_rev_modelpool.png",
         "learners sampled from the modelling cohort")

    S = dict(label_design_cuts=ld_cuts, modelling_cuts=ds_cuts,
             table3_pairs=rows[0]["n_pairs"], table3_share_change=rows[0]["share_change"],
             fig1_pairs=fig_n, fig1_share_stay=fig_stay, fig1_pairs_by_split=by_split,
             fig1_labelled_instances_all_splits=int(labelled.sum()),
             fig1_labelled_but_week_t_undefined=undefined_t,
             transition_matrix_counts=M.astype(int).tolist(),
             sampled_learners_in_modelling_cohort=int(samp.in_modelling_cohort.sum()),
             sampled_learners_total=int(len(samp)),
             sampled_learners_with_bridged_gaps_in_original=int(
                 (samp.n_gaps_bridged_in_original > 0).sum()),
             total_gaps_bridged_in_original=int(samp.n_gaps_bridged_in_original.sum()),
             trajectory_pool_rule="weekly_labels.parquet, all OULAD sp, >=15 defined "
                                  "weeks; same RNG draw as figures.py, so the same 12 "
                                  "learners as the submitted Figure 1")
    dump_json(S, "r12_summary.json")
    print(defs.T.to_string())
    print(bridge.to_string(index=False))
    print(samp.to_string(index=False))
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
