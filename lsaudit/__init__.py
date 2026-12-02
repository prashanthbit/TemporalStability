"""lsaudit -- an evaluation audit kit for behaviour-derived learner-style labels.

The automatic learning-style detection literature reports accuracies of 97-99% while
studies with questionnaire ground truth report 75-89%. Three protocol choices explain
most of that gap, and all three are cheap to check:

1. the label is computed from the same behaviour that is fed to the model (leakage);
2. the split puts the same learner on both sides, or is random over time (leakage);
3. the label is degenerate, so a constant or copy-the-previous-period rule already
   scores near the ceiling.

`lsaudit` provides the four checks as a small, testable library:

    from lsaudit import (temporal_group_split, MajorityBaseline, PersistenceBaseline,
                         linear_probe_r2, label_family_probe, strict_family_ablation,
                         degeneracy_report)

It depends only on numpy, pandas and scikit-learn, and it makes no assumption about the
learning-style theory in use: a "label family" is simply the set of input columns the
label was computed from.

See lsaudit/README.md and lsaudit/example_oulad.py for a worked example on OULAD.
"""
from .baselines import MajorityBaseline, PersistenceBaseline
from .degeneracy import degeneracy_report
from .leakage import label_family_probe, linear_probe_r2, strict_family_ablation
from .metrics import scores
from .splits import (assert_no_group_leakage, group_holdout, temporal_group_split)

__version__ = "0.1.0"
__all__ = ["MajorityBaseline", "PersistenceBaseline", "degeneracy_report",
           "label_family_probe", "linear_probe_r2", "strict_family_ablation", "scores",
           "assert_no_group_leakage", "group_holdout", "temporal_group_split"]
