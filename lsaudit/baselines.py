"""The two baselines a learner-style forecasting paper must report.

Neither is in most published comparisons, and both are hard to beat. On OULAD the
copy-the-previous-week rule scores macro-F1 0.42-0.57 against a best model of 0.47-0.64.
"""
import numpy as np


class MajorityBaseline:
    """Always predict the most frequent training class."""

    def fit(self, y):
        y = np.asarray(y)
        y = y[~_isnan(y)]
        if len(y) == 0:
            raise ValueError("no labelled training rows")
        vals, counts = np.unique(y, return_counts=True)
        self.majority_ = vals[counts.argmax()]
        self.classes_ = vals
        return self

    def predict(self, n_or_X):
        n = n_or_X if np.isscalar(n_or_X) else len(n_or_X)
        return np.full(int(n), self.majority_)


class PersistenceBaseline:
    """Predict the label the learner had in the previous period.

    `fit` only records the training majority class, used wherever the previous-period
    label is undefined (the learner was inactive, or the index had no support).
    `predict` takes the previous-period labels of the rows to be scored.
    """

    def fit(self, y_train):
        self.majority_ = MajorityBaseline().fit(y_train).majority_
        return self

    def predict(self, previous_label):
        p = np.asarray(previous_label, dtype=float)
        out = np.where(np.isnan(p), float(self.majority_), p)
        self.fallback_share_ = float(np.isnan(p).mean())
        return out.astype(int)


def _isnan(a):
    a = np.asarray(a)
    if a.dtype.kind in "fc":
        return np.isnan(a)
    return np.zeros(len(a), bool)
