"""Corrected significance testing (supersedes the block x seed Wilcoxon in aggregate.py).

Why the old test was wrong
--------------------------
`block_scores.csv` holds 11 module x presentation blocks x 5 seeds = 55 rows, and for the
deterministic comparators (majority, persistence, logreg) the same value is repeated five
times per block. Treating 55 rows as independent pairs is pseudo-replication: there are
11 independent units, not 55. Those rows are kept in significance_tests.csv but marked
`superseded`.

What this script reports instead
--------------------------------
1. `wilcoxon_blocks_seed_averaged` - macro-F1 averaged over seeds within each block, then
   a Wilcoxon signed-rank test over the 11 blocks, exact p. The smallest attainable
   two-sided p with n = 11 is 2/2^11 = 0.000977, which is reported alongside every row so
   a reader can see the floor.
2. `bootstrap_learner_clustered` - 2,000 resamples of LEARNERS (id_student) with
   replacement; within a resample the macro-F1 of each method is recomputed from the
   learners' confusion counts and averaged over the 5 seeds; the statistic is the paired
   difference. Reports the mean difference, a 95% percentile CI and the share of
   resamples in which the difference has the opposite sign. This is the estimate the
   paper should quote: it respects both the clustering of instances within learners and
   the seed structure.

Run:  python significance.py     (about 1 minute)
Out:  results/significance_tests.csv   (old rows kept, marked superseded)
      results/significance_bootstrap_draws.csv  (summary of the bootstrap distributions)
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from config import RESULTS_DIR, SEED
from dataset import TARGETS, load_task
from harness import PRED_DIR
from aggregate import BASELINES, TEMPORAL, load_runs

N_BOOT = 2000
QUOTE = "PAPER SHOULD QUOTE THIS"


def macro_f1_from_counts(M):
    """M: (..., 3, 3) confusion matrices, rows = true, cols = predicted."""
    tp = np.einsum("...ii->...i", M)
    fp = M.sum(axis=-2) - tp
    fn = M.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f1.mean(axis=-1)


def learner_confusions(y, pred, gidx, n_groups):
    """Per-learner 3x3 confusion counts -> (n_groups, 9)."""
    cell = (y * 3 + pred).astype(np.int64)
    flat = gidx.astype(np.int64) * 9 + cell
    return np.bincount(flat, minlength=n_groups * 9).reshape(n_groups, 9)


def main():
    runs = load_runs()
    old_path = RESULTS_DIR / "significance_tests_superseded_blockxseed.csv"
    old = pd.read_csv(old_path) if old_path.exists() else pd.DataFrame()
    if len(old):
        old["status"] = "superseded"
        old["note"] = ("block x seed Wilcoxon: 11 blocks repeated over 5 seeds were "
                       "treated as 55 independent pairs (pseudo-replication)")
    rng = np.random.default_rng(SEED)
    rows, draws = [], []

    for tgt in [t for t in TARGETS if t in set(runs.target)]:
        sub = runs[(runs["mode"] == "full") & (runs.target == tgt)]
        if not len(sub):
            continue
        agg = sub.groupby("method").macro_f1.mean()
        av_t = [m for m in TEMPORAL if m in agg.index]
        av_b = [m for m in BASELINES if m in agg.index and m != "persistence"]
        if not av_t or not av_b:
            continue
        best_t = agg[av_t].idxmax()
        best_b = agg[av_b].idxmax()
        comparisons = [(best_t, "persistence"), (best_t, best_b), (best_b, "persistence")]

        tk = load_task(tgt, mode="full")
        te = tk["split"] == "test"
        y = tk["y"][te]
        r = tk["rows"][te]
        blocks = (r.code_module + "-" + r.code_presentation).to_numpy()
        ublk = np.unique(blocks)
        learners, gidx = np.unique(r.id_student.to_numpy(), return_inverse=True)
        n_g = len(learners)

        def preds(method):
            out = {}
            for s in sorted(sub[sub.method == method].seed.unique()):
                f = PRED_DIR / f"{tgt}__full__{method}__{s}.npy"
                if f.exists():
                    out[s] = np.load(f)
            return out

        cache = {m: preds(m) for m in {c for pair in comparisons for c in pair}}
        # one set of bootstrap weights per target, shared by all methods -> paired
        W = rng.multinomial(n_g, np.full(n_g, 1 / n_g), size=N_BOOT).astype(np.float64)

        boot = {}
        for m, pr in cache.items():
            if not pr:
                continue
            per_seed = []
            for s, p in pr.items():
                C = learner_confusions(y, p, gidx, n_g).astype(np.float64)
                M = (W @ C).reshape(N_BOOT, 3, 3)
                per_seed.append(macro_f1_from_counts(M))
            boot[m] = np.mean(per_seed, axis=0)

        for a, b in comparisons:
            if a not in cache or b not in cache or not cache[a] or not cache[b]:
                continue
            # ---- 1. seed-averaged block Wilcoxon (n = 11)
            sa, sb = [], []
            for blk in ublk:
                mask = blocks == blk
                sa.append(np.mean([f1_score(y[mask], p[mask], average="macro",
                                            zero_division=0) for p in cache[a].values()]))
                sb.append(np.mean([f1_score(y[mask], p[mask], average="macro",
                                            zero_division=0) for p in cache[b].values()]))
            sa, sb = np.array(sa), np.array(sb)
            st, pv = wilcoxon(sa, sb, method="exact")
            rows.append(dict(target=tgt, comparison=f"{a} vs {b}",
                             test="wilcoxon_blocks_seed_averaged", n_pairs=len(sa),
                             statistic=float(st), p_value=float(pv),
                             min_attainable_p=2 / 2 ** len(sa),
                             mean_diff_macro_f1=float((sa - sb).mean()),
                             status=QUOTE,
                             note=f"macro-F1 averaged over 5 seeds within each of "
                                  f"{len(sa)} module x presentation blocks; exact test"))
            # ---- 2. learner-clustered bootstrap
            d = boot[a] - boot[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(target=tgt, comparison=f"{a} vs {b}",
                             test="bootstrap_learner_clustered", n_pairs=N_BOOT,
                             statistic=float(np.mean(d)), p_value=np.nan,
                             min_attainable_p=np.nan,
                             mean_diff_macro_f1=float(np.mean(d)),
                             ci_low=float(lo), ci_high=float(hi),
                             share_draws_opposite_sign=float(
                                 (d <= 0).mean() if np.mean(d) > 0 else (d >= 0).mean()),
                             n_learners=int(n_g), status=QUOTE,
                             note=f"{N_BOOT} resamples of learners with replacement, "
                                  f"macro-F1 recomputed per resample and averaged over "
                                  f"5 seeds; paired (same resamples for both methods)"))
            draws.append(dict(target=tgt, comparison=f"{a} vs {b}",
                              mean=float(np.mean(d)), sd=float(np.std(d)),
                              p2_5=float(lo), p50=float(np.percentile(d, 50)),
                              p97_5=float(hi)))
            print(f"{tgt:20s} {a} vs {b}: block-Wilcoxon p={pv:.4g} (n={len(sa)}), "
                  f"bootstrap diff {np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)

    new = pd.DataFrame(rows)
    out = pd.concat([new, old], ignore_index=True)
    out.to_csv(RESULTS_DIR / "significance_tests.csv", index=False)
    pd.DataFrame(draws).to_csv(RESULTS_DIR / "significance_bootstrap_draws.csv",
                               index=False)
    print(f"\nwrote {len(new)} current rows and kept {len(old)} superseded rows")


if __name__ == "__main__":
    main()
