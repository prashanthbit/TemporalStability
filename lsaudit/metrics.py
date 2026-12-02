"""Metrics every learner-style paper should report together."""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score)


def scores(y_true, y_pred):
    """Accuracy, macro-F1, balanced accuracy and Cohen's kappa in one dict.

    Accuracy alone is the metric that makes a degenerate label look solved; macro-F1,
    balanced accuracy and kappa all collapse towards 1/n_classes, 1/n_classes and 0 for a
    constant predictor, which is why all four are returned together.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return dict(accuracy=float((y_true == y_pred).mean()),
                macro_f1=float(f1_score(y_true, y_pred, average="macro",
                                        zero_division=0)),
                balanced_acc=float(balanced_accuracy_score(y_true, y_pred)),
                kappa=float(cohen_kappa_score(y_true, y_pred)))
