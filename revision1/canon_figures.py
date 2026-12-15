"""Canonical figures (300 dpi, greyscale).

Figure 2: macro-F1 per method for the three indices, mean ± sd over 5 seeds (error bars),
          persistence drawn as a dashed line; no significance marks. Source:
          results/revision1/canonical/table4_main.csv (canon_analyse.py).
Figure 1: active-reflective stability. Panel (a): 12 learners drawn (rng seed 20260928)
          from the MODELLING cohort with >= 15 defined weeks; dashed lines = class cut
          points; lines broken at undefined weeks (no bridging). Panel (b): adjacent-week
          transition matrix of the modelling cohort, t >= 3, cohort and n in the title.
          Labels do not depend on the model fixes, so this figure is fix-invariant.

Run:  .venv/bin/python revision1/canon_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import canon_common as C
from canon_analyse import LABEL, ORDER

DPI = 300
KEY = ["code_module", "code_presentation", "id_student"]
T3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
TITLE = {"active_reflective": "active–reflective",
         "sensing_intuitive": "sensing–intuitive (DDD, FFF, GGG)",
         "sequential_global": "sequential–global"}
SHORT = {"majority": "majority", "logreg": "log. reg.", "rf": "random forest",
         "xgboost": "XGBoost", "kmeans_svm": "K-Means→SVM", "fcm_svm": "FCM→SVM",
         "spectral_svm": "spectral→SVM", "dpc_svm": "DPC→SVM", "lstm": "LSTM",
         "transformer": "Transformer"}


def figure2():
    t = pd.read_csv(C.CANON / "table4_main.csv")
    meths = [m for m in ORDER if m != "persistence"]
    hatches = ["", "///", "...", "\\\\\\", "xx", "--", "++", "oo", "**", "//"]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), sharey=True)
    for ax, tg in zip(axes, T3):
        v = t[t.target == tg].set_index("method")
        xs = np.arange(len(meths))
        for i, m in enumerate(meths):
            ax.bar(xs[i], v.loc[m, "macro_f1_mean"], 0.72,
                   yerr=v.loc[m, "macro_f1_sd"], capsize=2.5, color="0.8",
                   edgecolor="black", linewidth=0.8, hatch=hatches[i],
                   error_kw=dict(elinewidth=0.9, ecolor="black"))
        p = v.loc["persistence", "macro_f1_mean"]
        ax.axhline(p, color="black", linestyle="--", linewidth=1.5)
        ax.text(0.98, 0.97, f"persistence = {p:.3f}", transform=ax.transAxes, fontsize=8.5,
                ha="right", va="top",
                bbox=dict(facecolor="white", edgecolor="black", linewidth=0.6, pad=2.0))
        ax.set_xticks(xs)
        ax.set_xticklabels([SHORT[m] for m in meths], rotation=60, ha="right", fontsize=8)
        ax.set_title(TITLE[tg], fontsize=10)
        ax.set_ylim(0, 0.75)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    axes[0].set_ylabel("macro-F1, 2014 test presentations\n"
                       "bar = mean over 5 seeds, error bar = sd over seeds")
    fig.suptitle("Macro-F1 of every method; dashed line = persistence (copy week t)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(C.CANON / "fig2_macro_f1_persistence.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def cut(s, c):
    return pd.cut(s, [-np.inf, c[0], c[1], np.inf], labels=False)


def figure1(target="active_reflective", n_traj=12):
    cuts = json.load(open(C.RESULTS_DIR / "dataset_log.json"))[
        "empirical_quantile_cuts_train_only"][target]
    r = pd.read_parquet(C.PROC_DIR / "model_instances.parquet")
    dd = r.dropna(subset=[f"persist_{target}", f"cls_{target}"])
    n_pairs = len(dd)
    M = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            M[a, b] = ((dd[f"persist_{target}"] == a) & (dd[f"cls_{target}"] == b)).sum()
    P = M / M.sum(1, keepdims=True)
    stay = float(np.trace(M) / M.sum())
    msp = pd.read_parquet(C.PROC_DIR / "model_student_presentations.parquet")
    col = f"idx_{target}"
    lab = pd.read_parquet(C.PROC_DIR / "weekly_labels.parquet")
    lab = lab[lab[col].notna()].merge(msp[KEY], on=KEY, how="inner")
    n = lab.groupby(KEY, observed=True)[col].size()
    pool = n[n >= 15].index
    rng = np.random.default_rng(C.SEED)
    pick = [pool[i] for i in rng.choice(len(pool), size=n_traj, replace=False)]
    fig = plt.figure(figsize=(12, 4.8))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.28)
    inner = outer[0].subgridspec(3, 4, hspace=0.12, wspace=0.10)
    rows = []
    for i, k in enumerate(pick):
        s = lab[(lab.code_module == k[0]) & (lab.code_presentation == k[1]) &
                (lab.id_student == k[2])].sort_values("week")
        w, v = s.week.to_numpy(), s[col].to_numpy()
        rows.append(dict(code_module=k[0], code_presentation=k[1], id_student=int(k[2]),
                         n_defined_weeks=len(w), n_gaps=int((np.diff(w) > 1).sum())))
        ax = fig.add_subplot(inner[i // 4, i % 4])
        for c in cuts:
            ax.axhline(c, color="0.35", linestyle=(0, (4, 2)), linewidth=0.8)
        brk = np.where(np.diff(w) > 1)[0] + 1
        for sw, sv in zip(np.split(w, brk), np.split(v, brk)):
            ax.plot(sw, sv, color="black", linewidth=1.0, marker="o", markersize=2.0)
        ax.set_ylim(-1.12, 1.12); ax.set_xlim(-1, 39); ax.tick_params(labelsize=7)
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
    fig.text(0.36, 0.015, "course week (gaps = weeks with no click in either pole; "
             "not bridged)", ha="center", fontsize=9)
    fig.text(0.36, 0.96, f"(a) {n_traj} learners sampled from the modelling cohort; dashed "
             f"lines = class cut points {cuts[0]:.3f} and {cuts[1]:.3f}", ha="center",
             fontsize=9.5)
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
    ax.set_title(f"(b) modelling cohort (19,384 student-presentations), t ≥ 3\n"
                 f"n = {n_pairs:,} adjacent-week pairs; {stay * 100:.1f}% stay",
                 fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised probability")
    fig.suptitle("active–reflective: the weekly indicator is not a stable trait",
                 fontsize=11, y=1.02)
    fig.savefig(C.CANON / "fig1_stability_active_reflective.png", dpi=DPI,
                bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(C.CANON / "fig1_sampled_learners.csv", index=False)
    json.dump(dict(n_pairs=int(n_pairs), share_stay=stay, cuts=cuts,
                   counts=M.astype(int).tolist(), pool_size=int(len(pool)),
                   n_student_presentations_modelling=int(len(msp))),
              open(C.CANON / "fig1_summary.json", "w"), indent=1)


if __name__ == "__main__":
    figure1()
    figure2()
