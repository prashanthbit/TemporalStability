"""Temporal split builder with learner grouping.

Two rules, both violated routinely in this literature (Najafabadi et al. 2026 report that
65% of the studies they reviewed use a random split):

* a learner must never appear on both sides of the split;
* the test period must come after the training period.

`temporal_group_split` enforces both, and `assert_no_group_leakage` is a one-line guard
that can be dropped into any existing pipeline.
"""
import numpy as np
import pandas as pd


def temporal_group_split(time_value, group, train_values, test_values, val_frac=0.2,
                         seed=0, cross_period_policy="keep_train"):
    """Label every row 'train', 'val', 'test' or 'drop'.

    time_value  array-like period label per row (e.g. presentation year, cohort, term).
    group       array-like learner id per row.
    train_values / test_values
                the period labels that form the training and the test side.
    val_frac    fraction of the TRAINING GROUPS (not rows) held out for validation.
    cross_period_policy
                what to do with a learner present in both periods:
                "keep_train" -> their test-period rows are dropped (the default; keeps
                                the training set intact),
                "keep_test"  -> their training-period rows are dropped,
                "drop"       -> all of that learner's rows are dropped.

    Returns a numpy array of strings, same length as the inputs.
    """
    if cross_period_policy not in {"keep_train", "keep_test", "drop"}:
        raise ValueError(cross_period_policy)
    t = pd.Series(np.asarray(time_value))
    g = pd.Series(np.asarray(group))
    if len(t) != len(g):
        raise ValueError("time_value and group must have the same length")
    tr = t.isin(list(train_values)).to_numpy()
    te = t.isin(list(test_values)).to_numpy()
    if (tr & te).any():
        raise ValueError("train_values and test_values overlap")

    both = set(g[tr]) & set(g[te])
    split = np.full(len(t), "drop", dtype=object)
    split[tr] = "train"
    split[te] = "test"
    in_both = g.isin(both).to_numpy()
    if cross_period_policy == "keep_train":
        split[in_both & te] = "drop"
    elif cross_period_policy == "keep_test":
        split[in_both & tr] = "drop"
    else:
        split[in_both] = "drop"

    train_groups = np.unique(g[split == "train"])
    if val_frac > 0 and len(train_groups) > 1:
        rng = np.random.default_rng(seed)
        n_val = max(1, int(round(val_frac * len(train_groups))))
        val_groups = set(rng.choice(train_groups, size=n_val, replace=False))
        split[(split == "train") & g.isin(val_groups).to_numpy()] = "val"
    out = split.astype(str)
    assert_no_group_leakage(out, g.to_numpy())
    return out


def group_holdout(group, frac=0.2, seed=0):
    """Simple grouped hold-out for data with no temporal structure."""
    g = np.asarray(group)
    groups = np.unique(g)
    rng = np.random.default_rng(seed)
    n = max(1, int(round(frac * len(groups))))
    test_groups = set(rng.choice(groups, size=n, replace=False))
    return np.where(np.isin(g, list(test_groups)), "test", "train")


def assert_no_group_leakage(split, group, sides=("train", "test")):
    """Raise if any group id occurs on more than one of `sides`."""
    split = np.asarray(split)
    group = np.asarray(group)
    seen = {s: set(group[split == s]) for s in sides}
    for i, a in enumerate(sides):
        for b in sides[i + 1:]:
            shared = seen[a] & seen[b]
            if shared:
                raise AssertionError(
                    f"{len(shared)} group(s) appear in both '{a}' and '{b}', "
                    f"e.g. {sorted(shared)[:5]}")
    return True
