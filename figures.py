"""Paper figures: per-learner indicator trajectories + class-transition matrices, and
macro-F1 by method with the persistence baseline drawn across as a reference rule.

All figures are 300 dpi and readable in greyscale (grey fills + hatching, black
reference lines, Greys colormap, no colour-only encoding). Axis labels stand alone.

Run:  python figures.py
Out:  results/fig_stability_<index>.png        (trajectories + transition matrix)
      results/fig_transition_matrix_<index>.csv
      results/fig_macro_f1_with_persistence.png
      results/transition_summary.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROC_DIR, RESULTS_DIR, SEED
from dataset import TARGET_MODULES, load_task
from aggregate import METHOD_ORDER, load_runs

DPI = 300
INDICES3 = ["active_reflective", "sensing_intuitive", "sequential_global"]
LABELS = {"active_reflective": "active–reflective",
          "sensing_intuitive": "sensing–intuitive",
          "sequential_global": "navigation breadth (sequential–global proxy)"}
N_TRAJ = 12
STYLES = [(0, ()), (0, (4, 2)), (0, (1, 1.5)), (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)),
          (0, (6, 2))]
GREYS = ["0.0", "0.35", "0.6"]


def transition_matrix(target):
    """3x3 counts of (class at week t -> class at week t+1) on the canonical instances."""
    r = pd.read_parquet(PROC_DIR / "model_instances.parquet")
    d = r[[f"persist_{target}", f"cls_{target}", "split"]].dropna()
    M = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            M[a, b] = ((d[f"persist_{target}"] == a) & (d[f"cls_{target}"] == b)).sum()
    return M, int(len(d))


def trajectories(target, rng):
    """Weekly index values for a sample of learners with a long active spell."""
    lab = pd.read_parquet(PROC_DIR / "weekly_labels.parquet")
    col = f"idx_{target}"
    mods = TARGET_MODULES.get(target)
    if mods:
        lab = lab[lab.code_module.isin(mods)]
    lab = lab[lab[col].notna()]
    n = lab.groupby(["code_module", "code_presentation", "id_student"])[col].size()
    pool = n[n >= 15].index
    pick = [pool[i] for i in rng.choice(len(pool), size=N_TRAJ, replace=False)]
    out = []
    for k in pick:
        s = lab[(lab.code_module == k[0]) & (lab.code_presentation == k[1]) &
                (lab.id_student == k[2])].sort_values("week")
        out.append((s.week.to_numpy(), s[col].to_numpy()))
    return out


def main():
    rng = np.random.default_rng(SEED)
    summary = []
    for target in INDICES3:
        M, n_pairs = transition_matrix(target)
        P = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
        pd.DataFrame(M, index=[f"t=class{c}" for c in range(3)],
                     columns=[f"t+1=class{c}" for c in range(3)]).to_csv(
            RESULTS_DIR / f"fig_transition_matrix_{target}.csv")
        summary.append(dict(index=target, n_transitions=n_pairs,
                            share_staying=float(np.trace(M) / M.sum()),
                            **{f"p_{a}_to_{b}": float(P[a, b])
                               for a in range(3) for b in range(3)}))

        fig = plt.figure(figsize=(12, 4.6))
        outer = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.28)
        inner = outer[0].subgridspec(3, 4, hspace=0.12, wspace=0.10)
        traj = trajectories(target, rng)
        for i, (w, v) in enumerate(traj):
            ax = fig.add_subplot(inner[i // 4, i % 4])
            ax.axhline(0, color="0.6", linewidth=0.6)
            ax.plot(w, v, color="black", linewidth=1.0, marker="o", markersize=2.0)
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
        fig.text(0.02, 0.5, f"weekly {LABELS[target]} index  (−1 = pole B, +1 = pole A)",
                 rotation=90, va="center", fontsize=9)
        fig.text(0.36, 0.015, "course week", ha="center", fontsize=9)
        fig.text(0.36, 0.96, f"(a) {N_TRAJ} sampled learners, one panel each",
                 ha="center", fontsize=10)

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
        ax.set_title(f"(b) transitions, n = {n_pairs:,}\n"
                     f"{np.trace(M)/M.sum()*100:.1f}% stay in the same class", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised probability")
        fig.suptitle(f"{LABELS[target]}: the weekly indicator is not a stable trait",
                     fontsize=11, y=1.02)
        fig.savefig(RESULTS_DIR / f"fig_stability_{target}.png", dpi=DPI,
                    bbox_inches="tight")
        plt.close(fig)

    pd.DataFrame(summary).to_csv(RESULTS_DIR / "transition_summary.csv", index=False)

    # ------------------------------------------------- macro-F1 with persistence rule
    runs = load_runs()
    full = runs[runs["mode"] == "full"]
    agg = full.groupby(["target", "method"]).macro_f1.agg(["mean", "std"]).reset_index()
    tgs = [t for t in INDICES3 if t in set(agg.target)]
    meths = [m for m in METHOD_ORDER if m in set(agg.method) and m != "persistence"]
    hatches = ["", "///", "...", "\\\\\\", "xx", "--", "++", "oo", "**", "//"]
    fig, axes = plt.subplots(1, len(tgs), figsize=(4.6 * len(tgs), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tgs):
        vals = agg[agg.target == t].set_index("method")
        xs = np.arange(len(meths))
        for i, m in enumerate(meths):
            if m not in vals.index:
                continue
            ax.bar(xs[i], vals.loc[m, "mean"], 0.72,
                   yerr=0 if pd.isna(vals.loc[m, "std"]) else vals.loc[m, "std"],
                   capsize=2.5, color="0.78", edgecolor="black", linewidth=0.8,
                   hatch=hatches[i % len(hatches)])
        if "persistence" in vals.index:
            p = vals.loc["persistence", "mean"]
            ax.axhline(p, color="black", linestyle="--", linewidth=1.6)
            ax.text(-0.35, p + 0.012, f"persistence baseline {p:.3f}", ha="left",
                    va="bottom", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.set_xticks(xs); ax.set_xticklabels(meths, rotation=60, ha="right", fontsize=8)
        ax.set_title(LABELS[t], fontsize=10)
        ax.set_ylim(0, 0.72); ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    axes[0].set_ylabel("macro-F1 on the 2014 test presentations\n(mean ± sd over 5 seeds)")
    fig.suptitle("Every method against the persistence baseline (dashed rule)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_macro_f1_with_persistence.png", dpi=DPI,
                bbox_inches="tight")
    plt.close(fig)
    print(pd.DataFrame(summary)[["index", "n_transitions", "share_staying"]].to_string(
        index=False))


if __name__ == "__main__":
    main()
