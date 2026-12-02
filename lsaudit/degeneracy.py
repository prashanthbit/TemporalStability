"""Degeneracy detector.

A label is degenerate when a rule that uses no behaviour at all -- always predict the
majority class, or copy the learner's previous period -- already scores near the ceiling.
Reporting accuracy on such a label manufactures a 97-99% headline. The OULAD
`visual_verbal` indicator is the worked example: 98.9% of test weeks sit in one class, so
the majority rule scores 98.9% accuracy and macro-F1 0.33.

`degeneracy_report` returns the numbers and a boolean verdict, so it can be used as a
gate in a pipeline rather than as a figure someone has to read.
"""
import numpy as np

from .baselines import MajorityBaseline, PersistenceBaseline
from .metrics import scores


def degeneracy_report(y_train, y_test, previous_label_test=None,
                      accuracy_ceiling=0.90, macro_f1_ceiling=0.90,
                      min_class_share=0.05):
    """Flag a label whose trivial baselines already score near the ceiling.

    y_train, y_test        integer class labels
    previous_label_test    the learner's previous-period label for each test row
                           (float array, NaN where undefined); enables the persistence
                           part of the report
    accuracy_ceiling       a trivial rule scoring above this on ACCURACY is a red flag
    macro_f1_ceiling       ... or above this on MACRO-F1
    min_class_share        classes rarer than this in the test set are reported as
                           "unsupported"; a label with an unsupported class cannot be
                           evaluated with macro-F1 in a meaningful way

    Returns a dict; `is_degenerate` is True if any trivial rule passes a ceiling or a
    class is unsupported.
    """
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)
    classes = np.unique(np.concatenate([y_train, y_test]))
    shares = {int(c): float((y_test == c).mean()) for c in classes}
    maj = MajorityBaseline().fit(y_train)
    maj_scores = scores(y_test, maj.predict(len(y_test)))

    out = dict(n_train=int(len(y_train)), n_test=int(len(y_test)),
               n_classes=int(len(classes)), test_class_shares=shares,
               majority_class=int(maj.majority_),
               majority_test_share=float(max(shares.values())),
               majority_baseline=maj_scores,
               unsupported_classes=[c for c, s in shares.items() if s < min_class_share])
    flags = []
    if maj_scores["accuracy"] > accuracy_ceiling:
        flags.append(f"majority rule reaches accuracy {maj_scores['accuracy']:.3f}")
    if maj_scores["macro_f1"] > macro_f1_ceiling:
        flags.append(f"majority rule reaches macro-F1 {maj_scores['macro_f1']:.3f}")
    if out["unsupported_classes"]:
        flags.append(f"class(es) {out['unsupported_classes']} below "
                     f"{min_class_share:.0%} of the test rows")

    if previous_label_test is not None:
        pers = PersistenceBaseline().fit(y_train)
        p = pers.predict(previous_label_test)
        pers_scores = scores(y_test, p)
        out["persistence_baseline"] = pers_scores
        out["persistence_fallback_share"] = pers.fallback_share_
        if pers_scores["accuracy"] > accuracy_ceiling:
            flags.append(f"persistence reaches accuracy {pers_scores['accuracy']:.3f}")
        if pers_scores["macro_f1"] > macro_f1_ceiling:
            flags.append(f"persistence reaches macro-F1 {pers_scores['macro_f1']:.3f}")

    out["flags"] = flags
    out["is_degenerate"] = bool(flags)
    out["verdict"] = ("DEGENERATE: " + "; ".join(flags)) if flags else \
        "no trivial rule reaches the ceiling"
    return out
