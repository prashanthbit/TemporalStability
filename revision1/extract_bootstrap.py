"""Learner-clustered paired bootstrap, identical in construction to significance.py
(2,000 multinomial resamples of learners, macro-F1 recomputed from per-learner confusion
counts, averaged over the available seeds, same resample weights for both methods)."""
import numpy as np

# numpy 2.x on this machine raises spurious FP flags from the BLAS matmul kernel (see
# run_tabular.py / label_design.py); outputs are checked finite below.
np.seterr(all="ignore")

from extract_common import PRED_DIR, SEED
from harness import SEEDS

N_BOOT = 2000


def macro_f1_from_counts(M):
    tp = np.einsum("...ii->...i", M)
    fp = M.sum(axis=-2) - tp
    fn = M.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean(axis=-1)


def learner_confusions(y, pred, gidx, n_groups):
    flat = gidx.astype(np.int64) * 9 + (y * 3 + pred).astype(np.int64)
    return np.bincount(flat, minlength=n_groups * 9).reshape(n_groups, 9)


def load_preds(target, mode, method):
    out = {}
    for s in SEEDS:
        f = PRED_DIR / f"{target}__{mode}__{method}__{s}.npy"
        if f.exists():
            out[s] = np.load(f)
    return out


class PairedBootstrap:
    def __init__(self, y, learner_ids, seed=SEED):
        self.y = y
        _, self.gidx = np.unique(learner_ids, return_inverse=True)
        self.n_g = int(self.gidx.max() + 1)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.n_g, np.full(self.n_g, 1 / self.n_g),
                                 size=N_BOOT).astype(np.float64)
        self.cache = {}

    def dist(self, key, preds):
        if key not in self.cache:
            per = []
            for p in preds.values():
                C = learner_confusions(self.y, p, self.gidx, self.n_g).astype(np.float64)
                per.append(macro_f1_from_counts((self.W @ C).reshape(N_BOOT, 3, 3)))
            self.cache[key] = np.mean(per, axis=0)
        return self.cache[key]

    def compare(self, ka, pa, kb, pb):
        d = self.dist(ka, pa) - self.dist(kb, pb)
        assert np.isfinite(d).all()
        lo, hi = np.percentile(d, [2.5, 97.5])
        return dict(boot_mean_diff=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                    share_opposite_sign=float((d <= 0).mean() if d.mean() > 0
                                              else (d >= 0).mean()),
                    n_learners=self.n_g, n_boot=N_BOOT)
