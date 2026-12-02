# `lsaudit` — an evaluation audit kit for behaviour-derived learner-style labels

Studies that detect learning styles from behaviour report accuracies of 97–99%; studies
that validate against an ILS questionnaire report 75–89%. Most of that gap is explained by
three protocol choices, and all three can be checked in a few lines of code:

| Check | What it catches | Module |
|---|---|---|
| Leakage audit (linear probe + strict family ablation) | the label is computed from the same columns that are fed to the model | `lsaudit.leakage` |
| Majority and persistence baselines | the paper never reports what a constant or a copy-the-previous-period rule scores | `lsaudit.baselines` |
| Temporal split with learner grouping | the same learner sits on both sides of the split, or the split is random over time | `lsaudit.splits` |
| Degeneracy detector | the label is so one-sided that a trivial rule already scores near the ceiling | `lsaudit.degeneracy` |

`lsaudit` makes **no** assumption about which learning-style theory is in use. A "label
family" is just the set of input columns the label was computed from.

## Install

```bash
pip install -r lsaudit/requirements.txt     # numpy, pandas, scikit-learn (pinned)
```

Python ≥ 3.9. No other dependency; the worked example additionally needs the paper's own
`dataset.py` and its OULAD build.

## Use

```python
import numpy as np
from lsaudit import (temporal_group_split, MajorityBaseline, PersistenceBaseline,
                     label_family_probe, strict_family_ablation, degeneracy_report,
                     scores)

# 1. split: train on the 2013 cohort, test on 2014, no learner on both sides
split = temporal_group_split(df.year, df.student_id, train_values=[2013],
                             test_values=[2014], val_frac=0.2, seed=0)
tr, va, te = split == "train", split == "val", split == "test"

# 2. baselines you must report
maj = MajorityBaseline().fit(y[tr])
pers = PersistenceBaseline().fit(y[tr])
print(scores(y[te], maj.predict(te.sum())))
print(scores(y[te], pers.predict(previous_period_label[te])))

# 3. is the label already inside the inputs?
probe = label_family_probe(X, feature_names, index_value, tr, te,
                           label_family=[...],       # columns the label is built from
                           mixed_aggregates=[...])   # totals that still carry them
print({k: v["r2"] for k, v in probe.items()})

abl = strict_family_ablation(fit_predict, X, feature_names, y, tr, te,
                             label_family=[...], mixed_aggregates=[...])
print(abl["leak_estimate_full_minus_strict"])

# 4. is the label worth modelling at all?
rep = degeneracy_report(y[tr], y[te], previous_label_test=previous_period_label[te])
print(rep["verdict"])
```

### Notes on the pieces

* **`temporal_group_split`** returns `train`/`val`/`test`/`drop`. A learner present in both
  periods is resolved by `cross_period_policy` (`keep_train` by default) and never appears
  on two sides; `assert_no_group_leakage` is run before the result is returned.
* **`PersistenceBaseline`** falls back to the training majority class wherever the previous
  period label is undefined, and records `fallback_share_` so that share can be reported.
* **`linear_probe_r2`** standardises on the training rows, picks the ridge penalty on an
  internal 80/20 split of the *training* rows (`ridge="auto"`), and clips the standardised
  design matrix at ±10. Both safeguards are needed on clickstream data — rare behaviours
  produce z-scores in the hundreds on the far side of a temporal split — and neither uses
  a test row.
* **`strict_family_ablation`** runs three modes: `full`, `family` (drop the label's own
  columns) and `family_strict` (also drop aggregates that mix families, e.g. "total
  clicks", which still contain the label family). The `family` mode alone is not enough;
  the difference between `family` and `family_strict` is usually large.
* **`degeneracy_report`** flags a label if the majority rule or the persistence rule
  passes an accuracy/macro-F1 ceiling, or if a class holds less than 5% of the test rows.

## Worked example (OULAD)

```bash
cd papers/educational-data-mining/2026-temporal-explainable-learning-style/code
python -m lsaudit.example_oulad          # writes results/lsaudit_example_oulad.json
```

It audits two indicators from the paper: `active_reflective` (usable) and `visual_verbal`
(degenerate by construction). The degeneracy detector returns
`is_degenerate = True` for `visual_verbal` with the majority rule at 98.9% accuracy and
macro-F1 0.331 — the pathology that produces 99% headline numbers in this literature.

## Tests

```bash
python -m unittest discover -s lsaudit/tests -t .
```

24 tests, no network, no data files, under a second.

## Citation

If you use `lsaudit`, please cite the paper it was written for (see the repository root)
and the OULAD data set (Kuzilek, Hlosta & Zdrahal 2017, `10.1038/sdata.2017.171`).
