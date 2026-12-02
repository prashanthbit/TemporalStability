"""Leakage audit: how much of the label is already in the inputs?

Behaviour-derived style labels are computed from a subset of the input columns -- the
"label family". If those columns stay in the model's input, the model is partly reading
the label off its own features. Two checks:

* `label_family_probe` fits a plain linear probe on three feature blocks (family-only,
  disjoint-only, everything) and reports out-of-sample R^2 against the label. It is
  descriptive, cheap and hard to argue with: a high family-only R^2 and a near-zero
  disjoint R^2 means the reported accuracy is mostly label reconstruction.
* `strict_family_ablation` refits any model with the label family removed -- and, in the
  strict variant, with the aggregates that MIX families removed too (a "total clicks"
  column still contains the label family). The score drop is the leakage estimate.

The probe is fitted on the training rows and scored on the test rows, so the number is
not an in-sample artefact.
"""
import numpy as np


def linear_probe_r2(X, y, train_mask, test_mask, ridge="auto", clip=10.0,
                    alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4), seed=0):
    """Out-of-sample R^2 of a ridge probe.

    Features are standardised on the training rows; columns that are constant there are
    dropped. Two safeguards, both needed on real clickstream data and both leak-free:

    * `ridge="auto"` picks the penalty from `alphas` on an internal 80/20 split of the
      TRAINING rows. No test row is used in the choice.
    * `clip` bounds the standardised design matrix. Rare behaviours produce z-scores in
      the hundreds on the other side of a temporal split; without a bound the probe
      returns large negative R^2 that is a numerical artefact, not a finding.

    Returns {"r2", "n_features", "n_train", "n_test", "alpha"}.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    train_mask = np.asarray(train_mask, bool)
    test_mask = np.asarray(test_mask, bool)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    A, B = X[train_mask], X[test_mask]
    ytr, yte = y[train_mask], y[test_mask]
    ok = np.isfinite(A).all(axis=0)
    sd = np.where(ok, A.std(axis=0), 0.0)
    keep = sd > 1e-9
    if keep.sum() == 0 or len(ytr) == 0 or len(yte) == 0:
        return dict(r2=float("nan"), n_features=0, n_train=int(len(ytr)),
                    n_test=int(len(yte)), alpha=float("nan"))
    mu = A[:, keep].mean(axis=0)

    def design(M):
        Z = np.nan_to_num((M[:, keep] - mu) / sd[keep])
        if clip:
            Z = np.clip(Z, -clip, clip)
        return np.column_stack([np.ones(len(Z)), Z])

    Atr, Bte = design(A), design(B)

    def fit(Xd, yd, alpha):
        G = Xd.T @ Xd + alpha * np.eye(Xd.shape[1])
        G[0, 0] -= alpha                       # never penalise the intercept
        return np.linalg.solve(G, Xd.T @ yd)

    if ridge == "auto":
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(ytr))
        cut = max(1, int(0.8 * len(idx)))
        i1, i2 = idx[:cut], idx[cut:]
        best, alpha = -np.inf, alphas[0]
        for a in alphas:
            beta = fit(Atr[i1], ytr[i1], a)
            pred = Atr[i2] @ beta
            ss_res = float(((ytr[i2] - pred) ** 2).sum())
            ss_tot = float(((ytr[i2] - ytr[i1].mean()) ** 2).sum())
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
            if r2 > best:
                best, alpha = r2, a
    else:
        alpha = float(ridge)

    beta = fit(Atr, ytr, alpha)
    pred = Bte @ beta
    ss_res = float(((yte - pred) ** 2).sum())
    ss_tot = float(((yte - ytr.mean()) ** 2).sum())
    return dict(r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
                n_features=int(keep.sum()), n_train=int(len(ytr)),
                n_test=int(len(yte)), alpha=float(alpha))


def label_family_probe(X, feature_names, y, train_mask, test_mask, label_family,
                       mixed_aggregates=()):
    """R^2 of a linear probe on each feature block.

    label_family      column names the label was computed from (the "family").
    mixed_aggregates  columns that aggregate over ALL families (totals, counts of
                      distinct items, ratios); they carry the family indirectly.

    Returns one dict per block: `label_family`, `disjoint` (everything that is neither
    family nor mixed aggregate), `disjoint_plus_mixed`, `all_features`.
    """
    names = list(feature_names)
    if X.shape[1] != len(names):
        raise ValueError("feature_names must match X's second dimension")
    fam = set(label_family)
    mix = set(mixed_aggregates)
    blocks = {
        "label_family": [i for i, n in enumerate(names) if n in fam],
        "disjoint": [i for i, n in enumerate(names) if n not in fam and n not in mix],
        "disjoint_plus_mixed": [i for i, n in enumerate(names) if n not in fam],
        "all_features": list(range(len(names))),
    }
    out = {}
    for b, cols in blocks.items():
        if not cols:
            out[b] = dict(r2=float("nan"), n_features=0, n_train=0, n_test=0)
            continue
        out[b] = linear_probe_r2(np.asarray(X)[:, cols], y, train_mask, test_mask)
    return out


def strict_family_ablation(fit_predict, X, feature_names, y, train_mask, test_mask,
                           label_family, mixed_aggregates=(), extra_drop=(),
                           score_fn=None):
    """Refit a model three ways and report the score drop.

    fit_predict(X_train, y_train, X_test) -> predictions for X_test.
    Modes:
      full           every column;
      family         the label family removed (aggregates that mix families remain --
                     this is the ablation most papers stop at, and it is not enough);
      family_strict  label family + mixed aggregates + `extra_drop` removed.

    Returns {mode: {"score": ..., "n_features": ..., "dropped": [...]}}, plus
    "leak_estimate_full_minus_strict".
    """
    from .metrics import scores as _scores
    score_fn = score_fn or (lambda yt, yp: _scores(yt, yp)["macro_f1"])
    names = list(feature_names)
    X = np.asarray(X)
    fam, mix, extra = set(label_family), set(mixed_aggregates), set(extra_drop)
    modes = {"full": set(), "family": fam, "family_strict": fam | mix | extra}
    out = {}
    for mode, drop in modes.items():
        cols = [i for i, n in enumerate(names) if n not in drop]
        if not cols:
            raise ValueError(f"mode {mode} removes every column")
        p = fit_predict(X[np.asarray(train_mask)][:, cols],
                        np.asarray(y)[np.asarray(train_mask)],
                        X[np.asarray(test_mask)][:, cols])
        out[mode] = dict(score=float(score_fn(np.asarray(y)[np.asarray(test_mask)], p)),
                         n_features=len(cols),
                         dropped=sorted(n for n in names if n in drop))
    out["leak_estimate_full_minus_strict"] = (out["full"]["score"]
                                              - out["family_strict"]["score"])
    return out
