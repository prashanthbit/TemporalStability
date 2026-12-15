# Canonical revision-1 results

All numbers below are read from files in `code/results/revision1/canonical/` by `revision1/canon_build_doc.py`; nothing is typed by hand.

## 0. What changed and how

- Fix (a): standardisation statistics and arithmetic in float64, within module, train rows only. A column with train sd < 1e-6 over ALL train rows is dropped; a column with train sd < 1e-6 inside one module's train rows is set to 0 for that module (it carries no within-module information there). This removes the GGG artefact (stat__n_weeks_grid etc. constant in GGG-2013J). Values remain stored in float32. The static covariates given to the sequence models (Xstat) are unchanged (they were never standardised).
- Fix (b): `delta__week_norm` removed from the tabular inputs (the sequence view has no delta channel).
- Code: `revision1/canon_common.py` (fixes, output redirection), `canon_tabular.py`, `canon_temporal.py` (reuses `run_temporal.train_one`), `canon_shap.py`, `canon_robust.py` (reuses `run_mapping_robustness.run_cell`), `canon_cluster_cost.py`, `canon_analyse.py`, `canon_robust_tables.py`, `canon_figures.py`, `canon_build_doc.py`. Original scripts untouched.
- Predictions: `data/processed/revision1/preds/<index>__<mode>__<method>__<seed>[__val].npy`. Runs: `results/revision1/canonical/runs/model_runs_<shard>.csv`.

Columns removed / zeroed by fix (a) (`std_log.json`):

- active_reflective: dropped globally ['last__clicks_htmlactivity', 'mean8__clicks_htmlactivity', 'delta__clicks_htmlactivity', 'cummean__clicks_htmlactivity']; zeroed in GGG 64 columns; max |z| on test 140.9
- sensing_intuitive: dropped globally ['last__clicks_htmlactivity', 'last__clicks_sharedsubpage', 'mean8__clicks_htmlactivity', 'mean8__clicks_sharedsubpage', 'delta__clicks_htmlactivity', 'delta__clicks_sharedsubpage', 'cummean__clicks_htmlactivity', 'cummean__clicks_sharedsubpage', 'stat__code_module_AAA', 'stat__code_module_BBB', 'stat__code_module_EEE']; zeroed in GGG 57 columns; max |z| on test 107.5
- sequential_global: dropped globally ['last__clicks_htmlactivity', 'mean8__clicks_htmlactivity', 'delta__clicks_htmlactivity', 'cummean__clicks_htmlactivity']; zeroed in GGG 64 columns; max |z| on test 132.1
- visual_verbal: dropped globally ['last__clicks_htmlactivity', 'mean8__clicks_htmlactivity', 'delta__clicks_htmlactivity', 'cummean__clicks_htmlactivity']; zeroed in GGG 64 columns; max |z| on test 143.7

## 1. Table 4 (main forecasting table)

Source: `table4_main.csv` (also `.md`, `.tex`). Test = 2014 presentations; mean ± sd over seeds 20260928-20260932. `val` = validation macro-F1 (20% of 2013 learners) used for model selection.


| Index | Method | Macro-F1 | Balanced acc. | Kappa | Accuracy | Val macro-F1 |
|---|---|---|---|---|---|---|
| active_reflective | Majority class | 0.205 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.445 ± 0.000 | 0.165 ± 0.000 |
| active_reflective | Persistence (copy week t) | 0.568 ± 0.000 | 0.563 ± 0.000 | 0.361 ± 0.000 | 0.600 ± 0.000 | 0.574 ± 0.000 |
| active_reflective | Logistic regression | 0.592 ± 0.000 | 0.593 ± 0.000 | 0.396 ± 0.000 | 0.614 ± 0.000 | 0.600 ± 0.000 |
| active_reflective | Random forest | 0.611 ± 0.002 | 0.617 ± 0.002 | 0.427 ± 0.003 | 0.631 ± 0.003 | 0.671 ± 0.001 |
| active_reflective | Gradient boosting (XGBoost) | 0.636 ± 0.000 | 0.637 ± 0.000 | 0.458 ± 0.001 | 0.654 ± 0.001 | 0.677 ± 0.001 |
| active_reflective | K-Means -> SVM | 0.545 ± 0.007 | 0.551 ± 0.006 | 0.329 ± 0.012 | 0.569 ± 0.010 | 0.618 ± 0.002 |
| active_reflective | Fuzzy C-Means -> SVM | 0.545 ± 0.007 | 0.551 ± 0.006 | 0.329 ± 0.012 | 0.569 ± 0.010 | 0.618 ± 0.002 |
| active_reflective | Spectral -> SVM | 0.545 ± 0.007 | 0.551 ± 0.006 | 0.329 ± 0.012 | 0.569 ± 0.010 | 0.618 ± 0.002 |
| active_reflective | Density peaks -> SVM | 0.545 ± 0.007 | 0.551 ± 0.006 | 0.329 ± 0.012 | 0.569 ± 0.010 | 0.617 ± 0.002 |
| active_reflective | LSTM | 0.621 ± 0.006 | 0.622 ± 0.004 | 0.435 ± 0.006 | 0.638 ± 0.005 | 0.669 ± 0.002 |
| active_reflective | Transformer | 0.618 ± 0.011 | 0.621 ± 0.008 | 0.431 ± 0.016 | 0.633 ± 0.012 | 0.666 ± 0.001 |
| sensing_intuitive | Majority class | 0.257 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.629 ± 0.000 | 0.246 ± 0.000 |
| sensing_intuitive | Persistence (copy week t) | 0.421 ± 0.000 | 0.419 ± 0.000 | 0.179 ± 0.000 | 0.606 ± 0.000 | 0.420 ± 0.000 |
| sensing_intuitive | Logistic regression | 0.412 ± 0.000 | 0.417 ± 0.000 | 0.230 ± 0.000 | 0.671 ± 0.000 | 0.456 ± 0.000 |
| sensing_intuitive | Random forest | 0.445 ± 0.001 | 0.452 ± 0.001 | 0.328 ± 0.001 | 0.700 ± 0.000 | 0.505 ± 0.001 |
| sensing_intuitive | Gradient boosting (XGBoost) | 0.466 ± 0.001 | 0.467 ± 0.000 | 0.345 ± 0.000 | 0.702 ± 0.000 | 0.529 ± 0.001 |
| sensing_intuitive | K-Means -> SVM | 0.419 ± 0.003 | 0.417 ± 0.003 | 0.203 ± 0.008 | 0.628 ± 0.003 | 0.448 ± 0.003 |
| sensing_intuitive | Fuzzy C-Means -> SVM | 0.418 ± 0.003 | 0.417 ± 0.003 | 0.202 ± 0.007 | 0.628 ± 0.002 | 0.447 ± 0.002 |
| sensing_intuitive | Spectral -> SVM | 0.419 ± 0.003 | 0.417 ± 0.003 | 0.203 ± 0.007 | 0.629 ± 0.002 | 0.448 ± 0.002 |
| sensing_intuitive | Density peaks -> SVM | 0.418 ± 0.003 | 0.417 ± 0.003 | 0.202 ± 0.007 | 0.628 ± 0.002 | 0.448 ± 0.002 |
| sensing_intuitive | LSTM | 0.502 ± 0.003 | 0.527 ± 0.004 | 0.314 ± 0.004 | 0.623 ± 0.009 | 0.523 ± 0.004 |
| sensing_intuitive | Transformer | 0.494 ± 0.006 | 0.523 ± 0.005 | 0.299 ± 0.008 | 0.611 ± 0.010 | 0.516 ± 0.008 |
| sequential_global | Majority class | 0.204 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.442 ± 0.000 | 0.163 ± 0.000 |
| sequential_global | Persistence (copy week t) | 0.486 ± 0.000 | 0.486 ± 0.000 | 0.250 ± 0.000 | 0.530 ± 0.000 | 0.525 ± 0.000 |
| sequential_global | Logistic regression | 0.537 ± 0.000 | 0.548 ± 0.000 | 0.342 ± 0.000 | 0.582 ± 0.000 | 0.603 ± 0.000 |
| sequential_global | Random forest | 0.545 ± 0.000 | 0.545 ± 0.000 | 0.328 ± 0.001 | 0.568 ± 0.000 | 0.649 ± 0.001 |
| sequential_global | Gradient boosting (XGBoost) | 0.561 ± 0.002 | 0.564 ± 0.002 | 0.359 ± 0.004 | 0.587 ± 0.003 | 0.653 ± 0.001 |
| sequential_global | K-Means -> SVM | 0.482 ± 0.002 | 0.485 ± 0.002 | 0.231 ± 0.002 | 0.502 ± 0.002 | 0.589 ± 0.002 |
| sequential_global | Fuzzy C-Means -> SVM | 0.482 ± 0.002 | 0.485 ± 0.002 | 0.231 ± 0.002 | 0.502 ± 0.001 | 0.589 ± 0.002 |
| sequential_global | Spectral -> SVM | 0.482 ± 0.002 | 0.485 ± 0.002 | 0.231 ± 0.002 | 0.502 ± 0.001 | 0.589 ± 0.002 |
| sequential_global | Density peaks -> SVM | 0.482 ± 0.002 | 0.485 ± 0.002 | 0.231 ± 0.002 | 0.502 ± 0.001 | 0.588 ± 0.002 |
| sequential_global | LSTM | 0.556 ± 0.002 | 0.555 ± 0.002 | 0.341 ± 0.002 | 0.573 ± 0.002 | 0.649 ± 0.001 |
| sequential_global | Transformer | 0.552 ± 0.004 | 0.554 ± 0.003 | 0.338 ± 0.003 | 0.570 ± 0.002 | 0.647 ± 0.002 |
| visual_verbal | Majority class | 0.331 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.989 ± 0.000 | 0.332 ± 0.000 |
| visual_verbal | Persistence (copy week t) | 0.384 ± 0.000 | 0.374 ± 0.000 | 0.139 ± 0.000 | 0.984 ± 0.000 | 0.382 ± 0.000 |
| visual_verbal | Logistic regression | 0.365 ± 0.000 | 0.353 ± 0.000 | 0.071 ± 0.000 | 0.985 ± 0.000 | 0.341 ± 0.000 |
| visual_verbal | Random forest | 0.332 ± 0.000 | 0.333 ± 0.000 | 0.001 ± 0.000 | 0.989 ± 0.000 | 0.332 ± 0.000 |
| visual_verbal | Gradient boosting (XGBoost) | 0.350 ± 0.002 | 0.343 ± 0.001 | 0.050 ± 0.006 | 0.989 ± 0.000 | 0.351 ± 0.003 |
| visual_verbal | LSTM | 0.353 ± 0.007 | 0.523 ± 0.008 | 0.094 ± 0.007 | 0.890 ± 0.012 | 0.345 ± 0.008 |
| visual_verbal | Transformer | 0.351 ± 0.010 | 0.520 ± 0.007 | 0.096 ± 0.019 | 0.887 ± 0.027 | 0.339 ± 0.010 |


### 1a. Change against the submitted Table 4 (macro-F1 means)

| target            | method       |   submitted_macro_f1 |   macro_f1_mean |   change |   n_seeds |
|:------------------|:-------------|---------------------:|----------------:|---------:|----------:|
| active_reflective | majority     |               0.2052 |          0.2052 |   0      |         5 |
| active_reflective | persistence  |               0.5678 |          0.5678 |   0      |         5 |
| active_reflective | logreg       |               0.5645 |          0.5923 |   0.0278 |         5 |
| active_reflective | rf           |               0.6102 |          0.6111 |   0.0009 |         5 |
| active_reflective | xgboost      |               0.6351 |          0.6356 |   0.0004 |         5 |
| active_reflective | kmeans_svm   |               0.5052 |          0.5447 |   0.0395 |         5 |
| active_reflective | fcm_svm      |               0.5074 |          0.5448 |   0.0374 |         5 |
| active_reflective | spectral_svm |               0.511  |          0.545  |   0.0339 |         5 |
| active_reflective | dpc_svm      |               0.5124 |          0.5445 |   0.0321 |         5 |
| active_reflective | lstm         |               0.6214 |          0.6211 |  -0.0004 |         5 |
| active_reflective | transformer  |               0.6222 |          0.6179 |  -0.0043 |         5 |
| sensing_intuitive | majority     |               0.2574 |          0.2574 |   0      |         5 |
| sensing_intuitive | persistence  |               0.4212 |          0.4212 |   0      |         5 |
| sensing_intuitive | logreg       |               0.3892 |          0.4121 |   0.0229 |         5 |
| sensing_intuitive | rf           |               0.4436 |          0.4445 |   0.0009 |         5 |
| sensing_intuitive | xgboost      |               0.4663 |          0.4664 |   0.0002 |         5 |
| sensing_intuitive | kmeans_svm   |               0.3974 |          0.4185 |   0.0211 |         5 |
| sensing_intuitive | fcm_svm      |               0.3958 |          0.4184 |   0.0226 |         5 |
| sensing_intuitive | spectral_svm |               0.3975 |          0.4186 |   0.0211 |         5 |
| sensing_intuitive | dpc_svm      |               0.3962 |          0.4184 |   0.0222 |         5 |
| sensing_intuitive | lstm         |               0.5016 |          0.5016 |   0      |         5 |
| sensing_intuitive | transformer  |               0.4934 |          0.4936 |   0.0002 |         5 |
| sequential_global | majority     |               0.2045 |          0.2045 |   0      |         5 |
| sequential_global | persistence  |               0.4856 |          0.4856 |   0      |         5 |
| sequential_global | logreg       |               0.4957 |          0.5372 |   0.0415 |         5 |
| sequential_global | rf           |               0.5452 |          0.5452 |   0      |         5 |
| sequential_global | xgboost      |               0.5592 |          0.5615 |   0.0023 |         5 |
| sequential_global | kmeans_svm   |               0.4626 |          0.4818 |   0.0192 |         5 |
| sequential_global | fcm_svm      |               0.4643 |          0.4818 |   0.0175 |         5 |
| sequential_global | spectral_svm |               0.4613 |          0.4818 |   0.0205 |         5 |
| sequential_global | dpc_svm      |               0.4628 |          0.4817 |   0.0189 |         5 |
| sequential_global | lstm         |               0.556  |          0.5558 |  -0.0002 |         5 |
| sequential_global | transformer  |               0.5543 |          0.5524 |  -0.0019 |         5 |
| visual_verbal     | majority     |               0.3314 |          0.3314 |   0      |         5 |
| visual_verbal     | persistence  |               0.3836 |          0.3836 |   0      |         5 |
| visual_verbal     | logreg       |               0.3294 |          0.3652 |   0.0358 |         5 |
| visual_verbal     | rf           |               0.3316 |          0.3317 |   0.0001 |         5 |
| visual_verbal     | xgboost      |               0.3499 |          0.3504 |   0.0004 |         5 |
| visual_verbal     | lstm         |               0.3557 |          0.3534 |  -0.0023 |         5 |
| visual_verbal     | transformer  |               0.3507 |          0.3508 |   0.0001 |         5 |

## 2. Per-block scores (module x presentation, seed-averaged macro-F1)

Source: `block_scores_seed_avg.csv` (long form with every seed: `block_scores_long.csv`).

| target            | block     |   majority |   persistence |   logreg |    rf |   xgboost |   kmeans_svm |   fcm_svm |   spectral_svm |   dpc_svm |   lstm |   transformer |
|:------------------|:----------|-----------:|--------------:|---------:|------:|----------:|-------------:|----------:|---------------:|----------:|-------:|--------------:|
| active_reflective | AAA-2014J |      0.212 |         0.557 |    0.538 | 0.59  |     0.596 |        0.569 |     0.568 |          0.568 |     0.568 |  0.598 |         0.59  |
| active_reflective | BBB-2014B |      0.11  |         0.474 |    0.501 | 0.486 |     0.514 |        0.464 |     0.464 |          0.465 |     0.464 |  0.522 |         0.499 |
| active_reflective | BBB-2014J |      0.258 |         0.513 |    0.483 | 0.363 |     0.51  |        0.325 |     0.325 |          0.325 |     0.323 |  0.465 |         0.471 |
| active_reflective | DDD-2014B |      0.132 |         0.505 |    0.548 | 0.582 |     0.586 |        0.511 |     0.511 |          0.511 |     0.511 |  0.578 |         0.569 |
| active_reflective | DDD-2014J |      0.161 |         0.533 |    0.558 | 0.568 |     0.551 |        0.536 |     0.536 |          0.536 |     0.536 |  0.566 |         0.559 |
| active_reflective | EEE-2014B |      0.222 |         0.537 |    0.563 | 0.555 |     0.581 |        0.524 |     0.525 |          0.524 |     0.523 |  0.579 |         0.568 |
| active_reflective | EEE-2014J |      0.185 |         0.56  |    0.601 | 0.597 |     0.624 |        0.555 |     0.555 |          0.555 |     0.555 |  0.621 |         0.619 |
| active_reflective | FFF-2014B |      0.22  |         0.515 |    0.575 | 0.554 |     0.576 |        0.542 |     0.542 |          0.543 |     0.543 |  0.572 |         0.563 |
| active_reflective | FFF-2014J |      0.215 |         0.535 |    0.598 | 0.599 |     0.613 |        0.576 |     0.576 |          0.576 |     0.576 |  0.609 |         0.602 |
| active_reflective | GGG-2014B |      0.247 |         0.539 |    0.522 | 0.584 |     0.597 |        0.551 |     0.551 |          0.551 |     0.551 |  0.578 |         0.573 |
| active_reflective | GGG-2014J |      0.259 |         0.52  |    0.504 | 0.567 |     0.578 |        0.527 |     0.528 |          0.528 |     0.527 |  0.553 |         0.556 |
| sensing_intuitive | DDD-2014B |      0.29  |         0.433 |    0.453 | 0.481 |     0.482 |        0.444 |     0.443 |          0.443 |     0.442 |  0.542 |         0.546 |
| sensing_intuitive | DDD-2014J |      0.277 |         0.451 |    0.429 | 0.473 |     0.473 |        0.431 |     0.431 |          0.432 |     0.43  |  0.533 |         0.53  |
| sensing_intuitive | FFF-2014B |      0.253 |         0.42  |    0.403 | 0.427 |     0.457 |        0.412 |     0.413 |          0.413 |     0.412 |  0.48  |         0.465 |
| sensing_intuitive | FFF-2014J |      0.246 |         0.428 |    0.398 | 0.419 |     0.454 |        0.402 |     0.402 |          0.402 |     0.403 |  0.462 |         0.453 |
| sensing_intuitive | GGG-2014B |      0.243 |         0.331 |    0.385 | 0.442 |     0.44  |        0.4   |     0.399 |          0.399 |     0.4   |  0.466 |         0.44  |
| sensing_intuitive | GGG-2014J |      0.239 |         0.336 |    0.391 | 0.456 |     0.458 |        0.389 |     0.388 |          0.388 |     0.387 |  0.453 |         0.429 |
| sequential_global | AAA-2014J |      0.224 |         0.467 |    0.362 | 0.541 |     0.556 |        0.463 |     0.464 |          0.463 |     0.464 |  0.541 |         0.532 |
| sequential_global | BBB-2014B |      0.044 |         0.402 |    0.474 | 0.38  |     0.388 |        0.414 |     0.414 |          0.414 |     0.414 |  0.427 |         0.408 |
| sequential_global | BBB-2014J |      0.241 |         0.412 |    0.395 | 0.239 |     0.371 |        0.218 |     0.218 |          0.218 |     0.218 |  0.273 |         0.242 |
| sequential_global | DDD-2014B |      0.093 |         0.442 |    0.463 | 0.486 |     0.52  |        0.395 |     0.395 |          0.395 |     0.395 |  0.516 |         0.508 |
| sequential_global | DDD-2014J |      0.095 |         0.439 |    0.467 | 0.484 |     0.483 |        0.453 |     0.453 |          0.453 |     0.453 |  0.482 |         0.483 |
| sequential_global | EEE-2014B |      0.274 |         0.419 |    0.481 | 0.41  |     0.445 |        0.453 |     0.453 |          0.454 |     0.453 |  0.475 |         0.441 |
| sequential_global | EEE-2014J |      0.248 |         0.462 |    0.506 | 0.479 |     0.516 |        0.497 |     0.497 |          0.497 |     0.497 |  0.517 |         0.504 |
| sequential_global | FFF-2014B |      0.246 |         0.447 |    0.462 | 0.491 |     0.511 |        0.449 |     0.45  |          0.449 |     0.449 |  0.529 |         0.524 |
| sequential_global | FFF-2014J |      0.245 |         0.475 |    0.522 | 0.524 |     0.546 |        0.512 |     0.512 |          0.512 |     0.511 |  0.55  |         0.549 |
| sequential_global | GGG-2014B |      0.207 |         0.413 |    0.411 | 0.479 |     0.485 |        0.447 |     0.446 |          0.445 |     0.445 |  0.496 |         0.478 |
| sequential_global | GGG-2014J |      0.224 |         0.411 |    0.412 | 0.477 |     0.488 |        0.442 |     0.441 |          0.442 |     0.442 |  0.484 |         0.474 |
| visual_verbal     | AAA-2014J |      0.5   |         0.5   |    0.5   | 0.5   |     0.5   |      nan     |   nan     |        nan     |   nan     |  0.431 |         0.43  |
| visual_verbal     | BBB-2014B |      0.333 |         0.333 |    0.333 | 0.333 |     0.333 |      nan     |   nan     |        nan     |   nan     |  0.329 |         0.326 |
| visual_verbal     | BBB-2014J |      0.331 |         0.339 |    0.339 | 0.331 |     0.331 |      nan     |   nan     |        nan     |   nan     |  0.347 |         0.341 |
| visual_verbal     | DDD-2014B |      0.33  |         0.379 |    0.37  | 0.33  |     0.354 |      nan     |   nan     |        nan     |   nan     |  0.294 |         0.294 |
| visual_verbal     | DDD-2014J |      0.325 |         0.4   |    0.373 | 0.326 |     0.353 |      nan     |   nan     |        nan     |   nan     |  0.311 |         0.309 |
| visual_verbal     | EEE-2014B |      0.333 |         0.333 |    0.336 | 0.333 |     0.333 |      nan     |   nan     |        nan     |   nan     |  0.336 |         0.339 |
| visual_verbal     | EEE-2014J |      0.333 |         0.348 |    0.328 | 0.333 |     0.333 |      nan     |   nan     |        nan     |   nan     |  0.337 |         0.331 |
| visual_verbal     | FFF-2014B |      0.333 |         0.341 |    0.333 | 0.333 |     0.333 |      nan     |   nan     |        nan     |   nan     |  0.333 |         0.337 |
| visual_verbal     | FFF-2014J |      0.333 |         0.355 |    0.339 | 0.333 |     0.333 |      nan     |   nan     |        nan     |   nan     |  0.334 |         0.335 |
| visual_verbal     | GGG-2014B |      1     |         1     |    1     | 1     |     1     |      nan     |   nan     |        nan     |   nan     |  0.9   |         0.566 |
| visual_verbal     | GGG-2014J |      1     |         1     |    1     | 1     |     1     |      nan     |   nan     |        nan     |   nan     |  0.9   |         0.7   |

### 2a. GGG blocks before/after the fix (`ggg_blocks_old_vs_new.csv`)

| target            | block     | method       |   submitted |   canonical |   change |
|:------------------|:----------|:-------------|------------:|------------:|---------:|
| active_reflective | GGG-2014B | dpc_svm      |       0.094 |       0.551 |    0.456 |
| active_reflective | GGG-2014B | fcm_svm      |       0.094 |       0.551 |    0.456 |
| active_reflective | GGG-2014B | kmeans_svm   |       0.094 |       0.551 |    0.456 |
| active_reflective | GGG-2014B | logreg       |       0.132 |       0.522 |    0.39  |
| active_reflective | GGG-2014B | lstm         |       0.578 |       0.578 |    0     |
| active_reflective | GGG-2014B | majority     |       0.247 |       0.247 |    0     |
| active_reflective | GGG-2014B | persistence  |       0.539 |       0.539 |    0     |
| active_reflective | GGG-2014B | rf           |       0.585 |       0.584 |   -0.001 |
| active_reflective | GGG-2014B | spectral_svm |       0.094 |       0.551 |    0.456 |
| active_reflective | GGG-2014B | transformer  |       0.57  |       0.573 |    0.003 |
| active_reflective | GGG-2014B | xgboost      |       0.587 |       0.597 |    0.01  |
| active_reflective | GGG-2014J | dpc_svm      |       0.072 |       0.527 |    0.455 |
| active_reflective | GGG-2014J | fcm_svm      |       0.072 |       0.528 |    0.456 |
| active_reflective | GGG-2014J | kmeans_svm   |       0.072 |       0.527 |    0.455 |
| active_reflective | GGG-2014J | logreg       |       0.072 |       0.504 |    0.432 |
| active_reflective | GGG-2014J | lstm         |       0.551 |       0.553 |    0.002 |
| active_reflective | GGG-2014J | majority     |       0.259 |       0.259 |    0     |
| active_reflective | GGG-2014J | persistence  |       0.52  |       0.52  |    0     |
| active_reflective | GGG-2014J | rf           |       0.565 |       0.567 |    0.002 |
| active_reflective | GGG-2014J | spectral_svm |       0.072 |       0.528 |    0.456 |
| active_reflective | GGG-2014J | transformer  |       0.553 |       0.556 |    0.004 |
| active_reflective | GGG-2014J | xgboost      |       0.579 |       0.578 |   -0     |
| sensing_intuitive | GGG-2014B | dpc_svm      |       0.243 |       0.4   |    0.157 |
| sensing_intuitive | GGG-2014B | fcm_svm      |       0.243 |       0.399 |    0.156 |
| sensing_intuitive | GGG-2014B | kmeans_svm   |       0.243 |       0.4   |    0.157 |
| sensing_intuitive | GGG-2014B | logreg       |       0.027 |       0.385 |    0.358 |
| sensing_intuitive | GGG-2014B | lstm         |       0.463 |       0.466 |    0.003 |
| sensing_intuitive | GGG-2014B | majority     |       0.243 |       0.243 |    0     |
| sensing_intuitive | GGG-2014B | persistence  |       0.331 |       0.331 |    0     |
| sensing_intuitive | GGG-2014B | rf           |       0.438 |       0.442 |    0.004 |
| sensing_intuitive | GGG-2014B | spectral_svm |       0.243 |       0.399 |    0.157 |
| sensing_intuitive | GGG-2014B | transformer  |       0.443 |       0.44  |   -0.002 |
| sensing_intuitive | GGG-2014B | xgboost      |       0.441 |       0.44  |   -0.001 |
| sensing_intuitive | GGG-2014J | dpc_svm      |       0.239 |       0.387 |    0.148 |
| sensing_intuitive | GGG-2014J | fcm_svm      |       0.239 |       0.388 |    0.149 |
| sensing_intuitive | GGG-2014J | kmeans_svm   |       0.239 |       0.389 |    0.15  |
| sensing_intuitive | GGG-2014J | logreg       |       0.239 |       0.391 |    0.152 |
| sensing_intuitive | GGG-2014J | lstm         |       0.454 |       0.453 |   -0.001 |
| sensing_intuitive | GGG-2014J | majority     |       0.239 |       0.239 |    0     |
| sensing_intuitive | GGG-2014J | persistence  |       0.336 |       0.336 |    0     |
| sensing_intuitive | GGG-2014J | rf           |       0.456 |       0.456 |    0     |
| sensing_intuitive | GGG-2014J | spectral_svm |       0.239 |       0.388 |    0.149 |
| sensing_intuitive | GGG-2014J | transformer  |       0.43  |       0.429 |   -0     |
| sensing_intuitive | GGG-2014J | xgboost      |       0.459 |       0.458 |   -0.001 |
| sequential_global | GGG-2014B | dpc_svm      |       0.132 |       0.445 |    0.313 |
| sequential_global | GGG-2014B | fcm_svm      |       0.132 |       0.446 |    0.314 |
| sequential_global | GGG-2014B | kmeans_svm   |       0.132 |       0.447 |    0.315 |
| sequential_global | GGG-2014B | logreg       |       0.207 |       0.411 |    0.204 |
| sequential_global | GGG-2014B | lstm         |       0.495 |       0.496 |    0.001 |
| sequential_global | GGG-2014B | majority     |       0.207 |       0.207 |    0     |
| sequential_global | GGG-2014B | persistence  |       0.413 |       0.413 |    0     |
| sequential_global | GGG-2014B | rf           |       0.478 |       0.479 |    0.001 |
| sequential_global | GGG-2014B | spectral_svm |       0.132 |       0.445 |    0.314 |
| sequential_global | GGG-2014B | transformer  |       0.481 |       0.478 |   -0.003 |
| sequential_global | GGG-2014B | xgboost      |       0.478 |       0.485 |    0.007 |
| sequential_global | GGG-2014J | dpc_svm      |       0.122 |       0.442 |    0.32  |
| sequential_global | GGG-2014J | fcm_svm      |       0.122 |       0.441 |    0.32  |
| sequential_global | GGG-2014J | kmeans_svm   |       0.122 |       0.442 |    0.32  |
| sequential_global | GGG-2014J | logreg       |       0.122 |       0.412 |    0.29  |
| sequential_global | GGG-2014J | lstm         |       0.479 |       0.484 |    0.005 |
| sequential_global | GGG-2014J | majority     |       0.224 |       0.224 |    0     |
| sequential_global | GGG-2014J | persistence  |       0.411 |       0.411 |    0     |
| sequential_global | GGG-2014J | rf           |       0.479 |       0.477 |   -0.001 |
| sequential_global | GGG-2014J | spectral_svm |       0.122 |       0.442 |    0.32  |
| sequential_global | GGG-2014J | transformer  |       0.472 |       0.474 |    0.001 |
| sequential_global | GGG-2014J | xgboost      |       0.486 |       0.488 |    0.002 |
| visual_verbal     | GGG-2014B | logreg       |       0     |       1     |    1     |
| visual_verbal     | GGG-2014B | lstm         |       0.9   |       0.9   |    0     |
| visual_verbal     | GGG-2014B | majority     |       1     |       1     |    0     |
| visual_verbal     | GGG-2014B | persistence  |       1     |       1     |    0     |
| visual_verbal     | GGG-2014B | rf           |       1     |       1     |    0     |
| visual_verbal     | GGG-2014B | transformer  |       0.766 |       0.566 |   -0.2   |
| visual_verbal     | GGG-2014B | xgboost      |       1     |       1     |    0     |
| visual_verbal     | GGG-2014J | logreg       |       1     |       1     |    0     |
| visual_verbal     | GGG-2014J | lstm         |       0.9   |       0.9   |    0     |
| visual_verbal     | GGG-2014J | majority     |       1     |       1     |    0     |
| visual_verbal     | GGG-2014J | persistence  |       1     |       1     |    0     |
| visual_verbal     | GGG-2014J | rf           |       1     |       1     |    0     |
| visual_verbal     | GGG-2014J | transformer  |       0.8   |       0.7   |   -0.1   |
| visual_verbal     | GGG-2014J | xgboost      |       1     |       1     |    0     |

## 3. Significance

Wilcoxon: scipy.stats.wilcoxon(zero_method='wilcox' [zero differences dropped], method='exact'); two-sided; seed-averaged block macro-F1; if a zero difference occurs scipy falls back to the normal approximation and this is flagged per row. scipy 1.13.1. Bootstrap: 2000 multinomial resamples of learners (id_student), rng seed 20260928, same resample weights for both methods, macro-F1 recomputed per resample and averaged over the 5 seeds; two-sided bootstrap p = 2 x min(share <= 0, share >= 0). Smallest attainable exact two-sided p: 11 blocks 0.000977, 6 blocks 0.03125.

### 3a. Model selection on VALIDATION macro-F1 (`model_selection_val.csv`)

| target            | kind         | selected   |   val_macro_f1_mean |   test_macro_f1_mean | candidates                                                                                                 |
|:------------------|:-------------|:-----------|--------------------:|---------------------:|:-----------------------------------------------------------------------------------------------------------|
| active_reflective | sequence     | lstm       |              0.669  |               0.6211 | lstm:0.6690;transformer:0.6664                                                                             |
| active_reflective | non_sequence | xgboost    |              0.6775 |               0.6356 | logreg:0.6002;rf:0.6713;xgboost:0.6775;kmeans_svm:0.6177;fcm_svm:0.6177;spectral_svm:0.6176;dpc_svm:0.6175 |
| sensing_intuitive | sequence     | lstm       |              0.5228 |               0.5016 | lstm:0.5228;transformer:0.5156                                                                             |
| sensing_intuitive | non_sequence | xgboost    |              0.5288 |               0.4664 | logreg:0.4563;rf:0.5048;xgboost:0.5288;kmeans_svm:0.4478;fcm_svm:0.4473;spectral_svm:0.4479;dpc_svm:0.4482 |
| sequential_global | sequence     | lstm       |              0.6495 |               0.5558 | lstm:0.6495;transformer:0.6465                                                                             |
| sequential_global | non_sequence | xgboost    |              0.653  |               0.5615 | logreg:0.6032;rf:0.6486;xgboost:0.6530;kmeans_svm:0.5887;fcm_svm:0.5886;spectral_svm:0.5888;dpc_svm:0.5885 |
| visual_verbal     | sequence     | lstm       |              0.3447 |               0.3534 | lstm:0.3447;transformer:0.3389                                                                             |
| visual_verbal     | non_sequence | xgboost    |              0.3513 |               0.3504 | logreg:0.3407;rf:0.3321;xgboost:0.3513                                                                     |

### 3b. Every model vs persistence, Holm over all 32 comparisons (`tests_vs_persistence.csv`)

| target            | model_a      | model_b     |   n_blocks |   n_blocks_a_better |   block_weighted_mean_diff |   pooled_diff |   wilcoxon_W |   wilcoxon_p |   n_zero_diffs | wilcoxon_method                                      |   boot_mean_diff |   boot_ci_low |   boot_ci_high |   boot_p_two_sided |   wilcoxon_p_holm_all |   boot_p_holm_all |
|:------------------|:-------------|:------------|-----------:|--------------------:|---------------------------:|--------------:|-------------:|-------------:|---------------:|:-----------------------------------------------------|-----------------:|--------------:|---------------:|-------------------:|----------------------:|------------------:|
| active_reflective | logreg       | persistence |         11 |                   7 |                     0.0183 |        0.0245 |           13 |       0.083  |              0 | exact                                                |           0.0245 |        0.0215 |         0.0275 |              0     |                1      |             0     |
| active_reflective | rf           | persistence |         11 |                  10 |                     0.0231 |        0.0433 |           11 |       0.0537 |              0 | exact                                                |           0.0433 |        0.0401 |         0.0466 |              0     |                1      |             0     |
| active_reflective | xgboost      | persistence |         11 |                  10 |                     0.0489 |        0.0678 |            1 |       0.002  |              0 | exact                                                |           0.0679 |        0.0652 |         0.0705 |              0     |                0.0625 |             0     |
| active_reflective | kmeans_svm   | persistence |         11 |                   7 |                    -0.0101 |       -0.0231 |           27 |       0.6377 |              0 | exact                                                |          -0.0231 |       -0.0266 |        -0.0196 |              0     |                1      |             0     |
| active_reflective | fcm_svm      | persistence |         11 |                   7 |                    -0.0099 |       -0.023  |           26 |       0.5771 |              0 | exact                                                |          -0.023  |       -0.0265 |        -0.0195 |              0     |                1      |             0     |
| active_reflective | spectral_svm | persistence |         11 |                   7 |                    -0.0099 |       -0.0228 |           26 |       0.5771 |              0 | exact                                                |          -0.0228 |       -0.0263 |        -0.0194 |              0     |                1      |             0     |
| active_reflective | dpc_svm      | persistence |         11 |                   7 |                    -0.0103 |       -0.0233 |           26 |       0.5771 |              0 | exact                                                |          -0.0232 |       -0.0267 |        -0.0197 |              0     |                1      |             0     |
| active_reflective | lstm         | persistence |         11 |                  10 |                     0.0411 |        0.0533 |            6 |       0.0137 |              0 | exact                                                |           0.0534 |        0.0506 |         0.0561 |              0     |                0.3828 |             0     |
| active_reflective | transformer  | persistence |         11 |                  10 |                     0.0345 |        0.0501 |            7 |       0.0186 |              0 | exact                                                |           0.0501 |        0.0475 |         0.0529 |              0     |                0.501  |             0     |
| sensing_intuitive | logreg       | persistence |          6 |                   3 |                     0.01   |       -0.0091 |            8 |       0.6875 |              0 | exact                                                |          -0.009  |       -0.0141 |        -0.0041 |              0     |                1      |             0     |
| sensing_intuitive | rf           | persistence |          6 |                   5 |                     0.0499 |        0.0233 |            2 |       0.0938 |              0 | exact                                                |           0.0234 |        0.0193 |         0.0278 |              0     |                1      |             0     |
| sensing_intuitive | xgboost      | persistence |          6 |                   6 |                     0.0607 |        0.0452 |            0 |       0.0312 |              0 | exact                                                |           0.0453 |        0.0409 |         0.05   |              0     |                0.8125 |             0     |
| sensing_intuitive | kmeans_svm   | persistence |          6 |                   3 |                     0.0132 |       -0.0027 |            8 |       0.6875 |              0 | exact                                                |          -0.0026 |       -0.0069 |         0.0021 |              0.254 |                1      |             0.888 |
| sensing_intuitive | fcm_svm      | persistence |          6 |                   3 |                     0.0129 |       -0.0028 |            8 |       0.6875 |              0 | exact                                                |          -0.0027 |       -0.007  |         0.0021 |              0.233 |                1      |             0.888 |
| sensing_intuitive | spectral_svm | persistence |          6 |                   3 |                     0.0132 |       -0.0026 |            8 |       0.6875 |              0 | exact                                                |          -0.0025 |       -0.0068 |         0.0022 |              0.257 |                1      |             0.888 |
| sensing_intuitive | dpc_svm      | persistence |          6 |                   3 |                     0.0127 |       -0.0028 |            8 |       0.6875 |              0 | exact                                                |          -0.0028 |       -0.007  |         0.002  |              0.222 |                1      |             0.888 |
| sensing_intuitive | lstm         | persistence |          6 |                   6 |                     0.0895 |        0.0804 |            0 |       0.0312 |              0 | exact                                                |           0.0805 |        0.0763 |         0.0851 |              0     |                0.8125 |             0     |
| sensing_intuitive | transformer  | persistence |          6 |                   6 |                     0.0775 |        0.0724 |            0 |       0.0312 |              0 | exact                                                |           0.0725 |        0.0682 |         0.0769 |              0     |                0.8125 |             0     |
| sequential_global | logreg       | persistence |         11 |                   8 |                     0.0152 |        0.0516 |           16 |       0.1475 |              0 | exact                                                |           0.0516 |        0.0486 |         0.0548 |              0     |                1      |             0     |
| sequential_global | rf           | persistence |         11 |                   8 |                     0.0185 |        0.0596 |           15 |       0.123  |              0 | exact                                                |           0.0596 |        0.0561 |         0.063  |              0     |                1      |             0     |
| sequential_global | xgboost      | persistence |         11 |                   9 |                     0.0474 |        0.0759 |            4 |       0.0068 |              0 | exact                                                |           0.0759 |        0.0729 |         0.079  |              0     |                0.2119 |             0     |
| sequential_global | kmeans_svm   | persistence |         11 |                   8 |                    -0.004  |       -0.0038 |           23 |       0.4131 |              0 | exact                                                |          -0.0037 |       -0.0073 |        -0.0003 |              0.039 |                1      |             0.252 |
| sequential_global | fcm_svm      | persistence |         11 |                   8 |                    -0.0042 |       -0.0038 |           23 |       0.4131 |              0 | exact                                                |          -0.0038 |       -0.0073 |        -0.0003 |              0.036 |                1      |             0.252 |
| sequential_global | spectral_svm | persistence |         11 |                   8 |                    -0.0041 |       -0.0038 |           23 |       0.4131 |              0 | exact                                                |          -0.0038 |       -0.0073 |        -0.0003 |              0.038 |                1      |             0.252 |
| sequential_global | dpc_svm      | persistence |         11 |                   8 |                    -0.0042 |       -0.0039 |           23 |       0.4131 |              0 | exact                                                |          -0.0039 |       -0.0075 |        -0.0005 |              0.029 |                1      |             0.232 |
| sequential_global | lstm         | persistence |         11 |                  10 |                     0.0458 |        0.0702 |           11 |       0.0537 |              0 | exact                                                |           0.0702 |        0.0669 |         0.0737 |              0     |                1      |             0     |
| sequential_global | transformer  | persistence |         11 |                  10 |                     0.0324 |        0.0668 |           11 |       0.0537 |              0 | exact                                                |           0.0668 |        0.0635 |         0.0701 |              0     |                1      |             0     |
| visual_verbal     | logreg       | persistence |         11 |                   2 |                    -0.007  |       -0.0184 |            6 |       0.0506 |              2 | normal approximation (scipy switched: zeros present) |          -0.0184 |       -0.0262 |        -0.0113 |              0     |                1      |             0     |
| visual_verbal     | rf           | persistence |         11 |                   3 |                    -0.0161 |       -0.0519 |            6 |       0.0506 |              2 | normal approximation (scipy switched: zeros present) |          -0.0518 |       -0.0597 |        -0.0446 |              0     |                1      |             0     |
| visual_verbal     | xgboost      | persistence |         11 |                   3 |                    -0.0114 |       -0.0332 |            6 |       0.0506 |              2 | normal approximation (scipy switched: zeros present) |          -0.0332 |       -0.0411 |        -0.0259 |              0     |                1      |             0     |
| visual_verbal     | lstm         | persistence |         11 |                   2 |                    -0.0432 |       -0.0301 |            5 |       0.0098 |              0 | exact                                                |          -0.03   |       -0.037  |        -0.0238 |              0     |                0.293  |             0     |
| visual_verbal     | transformer  | persistence |         11 |                   2 |                    -0.0926 |       -0.0328 |            5 |       0.0098 |              0 | exact                                                |          -0.0327 |       -0.0397 |        -0.0263 |              0     |                0.293  |             0     |

### 3c. Selected sequence vs selected non-sequence model, Holm over the 4 indices (`tests_seq_vs_nonseq.csv`)

| target            | model_a   | model_b   |   n_blocks |   n_blocks_a_better |   block_weighted_mean_diff |   pooled_diff |   wilcoxon_W |   wilcoxon_p |   n_zero_diffs | wilcoxon_method   |   boot_mean_diff |   boot_ci_low |   boot_ci_high |   boot_p_two_sided |   wilcoxon_p_holm_4targets |   boot_p_holm_4targets |
|:------------------|:----------|:----------|-----------:|--------------------:|---------------------------:|--------------:|-------------:|-------------:|---------------:|:------------------|-----------------:|--------------:|---------------:|-------------------:|---------------------------:|-----------------------:|
| active_reflective | lstm      | xgboost   |         11 |                   3 |                    -0.0079 |       -0.0145 |           15 |       0.123  |              0 | exact             |          -0.0145 |       -0.0161 |        -0.0128 |              0     |                     0.3691 |                  0     |
| sensing_intuitive | lstm      | xgboost   |          6 |                   5 |                     0.0288 |        0.0352 |            1 |       0.0625 |              0 | exact             |           0.0352 |        0.0315 |         0.039  |              0     |                     0.25   |                  0     |
| sequential_global | lstm      | xgboost   |         11 |                   6 |                    -0.0016 |       -0.0056 |           27 |       0.6377 |              0 | exact             |          -0.0056 |       -0.0074 |        -0.004  |              0     |                     0.6377 |                  0     |
| visual_verbal     | lstm      | xgboost   |         11 |                   5 |                    -0.0318 |        0.0031 |           16 |       0.1475 |              0 | exact             |           0.0032 |       -0.0021 |         0.0084 |              0.251 |                     0.3691 |                  0.251 |

## 4. Persistence-defined subset and per-class scores

Test rows where the week-t index is defined (persistence has something to copy); `macro_f1_complement` = the rows where it falls back to the training majority. Source: `persistence_subset.csv`.

| target            | method       | subset              |      n |   share_of_test |   macro_f1 |   macro_f1_complement |
|:------------------|:-------------|:--------------------|-------:|----------------:|-----------:|----------------------:|
| active_reflective | majority     | persistence_defined | 138620 |          0.7813 |     0.1922 |                0.2462 |
| active_reflective | persistence  | persistence_defined | 138620 |          0.7813 |     0.5958 |                0.2462 |
| active_reflective | logreg       | persistence_defined | 138620 |          0.7813 |     0.6073 |                0.4716 |
| active_reflective | rf           | persistence_defined | 138620 |          0.7813 |     0.6208 |                0.5171 |
| active_reflective | xgboost      | persistence_defined | 138620 |          0.7813 |     0.6447 |                0.5499 |
| active_reflective | kmeans_svm   | persistence_defined | 138620 |          0.7813 |     0.5574 |                0.4338 |
| active_reflective | fcm_svm      | persistence_defined | 138620 |          0.7813 |     0.5575 |                0.4338 |
| active_reflective | spectral_svm | persistence_defined | 138620 |          0.7813 |     0.5577 |                0.4338 |
| active_reflective | dpc_svm      | persistence_defined | 138620 |          0.7813 |     0.5571 |                0.4339 |
| active_reflective | lstm         | persistence_defined | 138620 |          0.7813 |     0.6294 |                0.5415 |
| active_reflective | transformer  | persistence_defined | 138620 |          0.7813 |     0.6281 |                0.533  |
| sensing_intuitive | majority     | persistence_defined |  64235 |          0.7201 |     0.2505 |                0.2741 |
| sensing_intuitive | persistence  | persistence_defined |  64235 |          0.7201 |     0.4305 |                0.2741 |
| sensing_intuitive | logreg       | persistence_defined |  64235 |          0.7201 |     0.4153 |                0.3861 |
| sensing_intuitive | rf           | persistence_defined |  64235 |          0.7201 |     0.4379 |                0.4597 |
| sensing_intuitive | xgboost      | persistence_defined |  64235 |          0.7201 |     0.4637 |                0.4609 |
| sensing_intuitive | kmeans_svm   | persistence_defined |  64235 |          0.7201 |     0.4156 |                0.4105 |
| sensing_intuitive | fcm_svm      | persistence_defined |  64235 |          0.7201 |     0.4155 |                0.4104 |
| sensing_intuitive | spectral_svm | persistence_defined |  64235 |          0.7201 |     0.4157 |                0.4105 |
| sensing_intuitive | dpc_svm      | persistence_defined |  64235 |          0.7201 |     0.4155 |                0.4102 |
| sensing_intuitive | lstm         | persistence_defined |  64235 |          0.7201 |     0.4896 |                0.4909 |
| sensing_intuitive | transformer  | persistence_defined |  64235 |          0.7201 |     0.4805 |                0.4899 |
| sequential_global | majority     | persistence_defined | 167907 |          0.8232 |     0.2088 |                0.1831 |
| sequential_global | persistence  | persistence_defined | 167907 |          0.8232 |     0.5308 |                0.1831 |
| sequential_global | logreg       | persistence_defined | 167907 |          0.8232 |     0.5503 |                0.463  |
| sequential_global | rf           | persistence_defined | 167907 |          0.8232 |     0.5544 |                0.4836 |
| sequential_global | xgboost      | persistence_defined | 167907 |          0.8232 |     0.573  |                0.4893 |
| sequential_global | kmeans_svm   | persistence_defined | 167907 |          0.8232 |     0.4914 |                0.4249 |
| sequential_global | fcm_svm      | persistence_defined | 167907 |          0.8232 |     0.4914 |                0.4245 |
| sequential_global | spectral_svm | persistence_defined | 167907 |          0.8232 |     0.4913 |                0.4247 |
| sequential_global | dpc_svm      | persistence_defined | 167907 |          0.8232 |     0.4912 |                0.4246 |
| sequential_global | lstm         | persistence_defined | 167907 |          0.8232 |     0.5652 |                0.4968 |
| sequential_global | transformer  | persistence_defined | 167907 |          0.8232 |     0.562  |                0.4917 |
| visual_verbal     | majority     | persistence_defined | 131545 |          0.7716 |     0.3317 |                0.3305 |
| visual_verbal     | persistence  | persistence_defined | 131545 |          0.7716 |     0.3977 |                0.3305 |
| visual_verbal     | logreg       | persistence_defined | 131545 |          0.7716 |     0.3774 |                0.3357 |
| visual_verbal     | rf           | persistence_defined | 131545 |          0.7716 |     0.3321 |                0.3305 |
| visual_verbal     | xgboost      | persistence_defined | 131545 |          0.7716 |     0.3563 |                0.3379 |
| visual_verbal     | lstm         | persistence_defined | 131545 |          0.7716 |     0.3572 |                0.3418 |
| visual_verbal     | transformer  | persistence_defined | 131545 |          0.7716 |     0.3563 |                0.3344 |

Per-class precision/recall/F1 (seed-averaged), visual_verbal (`per_class_pooled.csv` has all indices):

| target        | method      |   cls |   precision |   recall |     f1 |   support |   test_share |
|:--------------|:------------|------:|------------:|---------:|-------:|----------:|-------------:|
| visual_verbal | majority    |     0 |      0.9886 |   1      | 0.9943 |    168535 |       0.9886 |
| visual_verbal | majority    |     1 |      0      |   0      | 0      |       294 |       0.0017 |
| visual_verbal | majority    |     2 |      0      |   0      | 0      |      1651 |       0.0097 |
| visual_verbal | persistence |     0 |      0.99   |   0.9942 | 0.9921 |    168535 |       0.9886 |
| visual_verbal | persistence |     1 |      0.0049 |   0.0034 | 0.004  |       294 |       0.0017 |
| visual_verbal | persistence |     2 |      0.2018 |   0.1254 | 0.1547 |      1651 |       0.0097 |
| visual_verbal | logreg      |     0 |      0.9892 |   0.9954 | 0.9923 |    168535 |       0.9886 |
| visual_verbal | logreg      |     1 |      0.0018 |   0.0034 | 0.0024 |       294 |       0.0017 |
| visual_verbal | logreg      |     2 |      0.304  |   0.0606 | 0.101  |      1651 |       0.0097 |
| visual_verbal | rf          |     0 |      0.9886 |   1      | 0.9943 |    168535 |       0.9886 |
| visual_verbal | rf          |     1 |      0      |   0      | 0      |       294 |       0.0017 |
| visual_verbal | rf          |     2 |      0.5    |   0.0004 | 0.0007 |      1651 |       0.0097 |
| visual_verbal | xgboost     |     0 |      0.9889 |   0.9997 | 0.9943 |    168535 |       0.9886 |
| visual_verbal | xgboost     |     1 |      0      |   0      | 0      |       294 |       0.0017 |
| visual_verbal | xgboost     |     2 |      0.4608 |   0.0303 | 0.0568 |      1651 |       0.0097 |
| visual_verbal | lstm        |     0 |      0.9955 |   0.8944 | 0.9422 |    168535 |       0.9886 |
| visual_verbal | lstm        |     1 |      0.005  |   0.0401 | 0.0088 |       294 |       0.0017 |
| visual_verbal | lstm        |     2 |      0.0599 |   0.6339 | 0.1093 |      1651 |       0.0097 |
| visual_verbal | transformer |     0 |      0.9956 |   0.8911 | 0.9403 |    168535 |       0.9886 |
| visual_verbal | transformer |     1 |      0.0046 |   0.0075 | 0.0036 |       294 |       0.0017 |
| visual_verbal | transformer |     2 |      0.0593 |   0.6626 | 0.1086 |      1651 |       0.0097 |

## 5. Family ablations (`ablation_table.csv`, `ablation_excluded_columns.json`)

`family` = partial (label's own activity types removed); `family_strict` = also every aggregate/lagged index that mixes activity families. Difference vs persistence: learner-clustered paired bootstrap, 2000 resamples, 95% CI.

| target            | mode          | method   |   macro_f1_mean |   macro_f1_sd |   n_seeds | n_features_note      |   diff_vs_persistence |   ci_low |   ci_high |   share_opposite_sign |
|:------------------|:--------------|:---------|----------------:|--------------:|----------:|:---------------------|----------------------:|---------:|----------:|----------------------:|
| active_reflective | full          | logreg   |          0.5923 |        0      |         5 | see excluded columns |                0.0245 |   0.0215 |    0.0275 |                 0     |
| active_reflective | full          | xgboost  |          0.6356 |        0.0002 |         5 | see excluded columns |                0.0679 |   0.0652 |    0.0705 |                 0     |
| active_reflective | full          | lstm     |          0.6211 |        0.0057 |         5 | see excluded columns |                0.0534 |   0.0506 |    0.0561 |                 0     |
| active_reflective | family        | logreg   |          0.5632 |        0      |         5 | see excluded columns |               -0.0046 |  -0.0082 |   -0.0012 |                 0.005 |
| active_reflective | family        | xgboost  |          0.5777 |        0.0028 |         5 | see excluded columns |                0.01   |   0.0063 |    0.0137 |                 0     |
| active_reflective | family        | lstm     |          0.6124 |        0.004  |         5 | see excluded columns |                0.0447 |   0.042  |    0.0475 |                 0     |
| active_reflective | family_strict | logreg   |          0.4689 |        0      |         5 | see excluded columns |               -0.0989 |  -0.1037 |   -0.0941 |                 0     |
| active_reflective | family_strict | xgboost  |          0.516  |        0.0006 |         5 | see excluded columns |               -0.0517 |  -0.0565 |   -0.0469 |                 0     |
| active_reflective | family_strict | lstm     |          0.5153 |        0.0026 |         5 | see excluded columns |               -0.0525 |  -0.0575 |   -0.0476 |                 0     |
| sensing_intuitive | full          | logreg   |          0.4121 |        0      |         5 | see excluded columns |               -0.009  |  -0.0141 |   -0.0041 |                 0     |
| sensing_intuitive | full          | xgboost  |          0.4664 |        0.0006 |         5 | see excluded columns |                0.0453 |   0.0409 |    0.05   |                 0     |
| sensing_intuitive | full          | lstm     |          0.5016 |        0.0031 |         5 | see excluded columns |                0.0805 |   0.0763 |    0.0851 |                 0     |
| sensing_intuitive | family        | logreg   |          0.3825 |        0      |         5 | see excluded columns |               -0.0386 |  -0.0439 |   -0.0333 |                 0     |
| sensing_intuitive | family        | xgboost  |          0.4492 |        0.001  |         5 | see excluded columns |                0.028  |   0.0234 |    0.0329 |                 0     |
| sensing_intuitive | family        | lstm     |          0.4859 |        0.0044 |         5 | see excluded columns |                0.0649 |   0.0602 |    0.0696 |                 0     |
| sensing_intuitive | family_strict | logreg   |          0.3643 |        0      |         5 | see excluded columns |               -0.0567 |  -0.0621 |   -0.0514 |                 0     |
| sensing_intuitive | family_strict | xgboost  |          0.4413 |        0.0016 |         5 | see excluded columns |                0.0202 |   0.0154 |    0.0251 |                 0     |
| sensing_intuitive | family_strict | lstm     |          0.4816 |        0.0043 |         5 | see excluded columns |                0.0605 |   0.0554 |    0.0655 |                 0     |
| sequential_global | full          | logreg   |          0.5372 |        0      |         5 | see excluded columns |                0.0516 |   0.0486 |    0.0548 |                 0     |
| sequential_global | full          | xgboost  |          0.5615 |        0.0024 |         5 | see excluded columns |                0.0759 |   0.0729 |    0.079  |                 0     |
| sequential_global | full          | lstm     |          0.5558 |        0.0022 |         5 | see excluded columns |                0.0702 |   0.0669 |    0.0737 |                 0     |
| sequential_global | family        | logreg   |          0.5235 |        0      |         5 | see excluded columns |                0.0379 |   0.0348 |    0.0411 |                 0     |
| sequential_global | family        | xgboost  |          0.5414 |        0.0011 |         5 | see excluded columns |                0.0558 |   0.0524 |    0.0592 |                 0     |
| sequential_global | family        | lstm     |          0.5594 |        0.0015 |         5 | see excluded columns |                0.0738 |   0.0709 |    0.0766 |                 0     |
| sequential_global | family_strict | logreg   |          0.4607 |        0      |         5 | see excluded columns |               -0.0249 |  -0.029  |   -0.0208 |                 0     |
| sequential_global | family_strict | xgboost  |          0.5052 |        0.0013 |         5 | see excluded columns |                0.0195 |   0.0154 |    0.0234 |                 0     |
| sequential_global | family_strict | lstm     |          0.5075 |        0.0003 |         5 | see excluded columns |                0.0219 |   0.0179 |    0.0257 |                 0     |

Excluded weekly columns (each enters the tabular view as last/mean8/delta/cummean and the sequence view as one channel):

- **active_reflective|family** (9): clicks_forumng, clicks_glossary, clicks_htmlactivity, clicks_oucollaborate, clicks_oucontent, clicks_ouwiki, clicks_resource, has_active_reflective, idx_active_reflective
- **active_reflective|family_strict** (24): active_week, clicks_forumng, clicks_glossary, clicks_htmlactivity, clicks_oucollaborate, clicks_oucontent, clicks_ouwiki, clicks_per_site, clicks_resource, clicks_total, has_active_reflective, has_sensing_intuitive, has_sequential_global, has_visual_verbal, idx_active_reflective, idx_sensing_intuitive, idx_sequential_global, idx_visual_verbal, n_active_days, n_new_sites, n_repeat_sites, n_sites, n_types_used, repeat_site_ratio
- **sensing_intuitive|family** (6): clicks_externalquiz, clicks_oucontent, clicks_questionnaire, clicks_quiz, has_sensing_intuitive, idx_sensing_intuitive
- **sensing_intuitive|family_strict** (21): active_week, clicks_externalquiz, clicks_oucontent, clicks_per_site, clicks_questionnaire, clicks_quiz, clicks_total, has_active_reflective, has_sensing_intuitive, has_sequential_global, has_visual_verbal, idx_active_reflective, idx_sensing_intuitive, idx_sequential_global, idx_visual_verbal, n_active_days, n_new_sites, n_repeat_sites, n_sites, n_types_used, repeat_site_ratio
- **sequential_global|family** (9): clicks_folder, clicks_homepage, clicks_oucontent, clicks_page, clicks_resource, clicks_subpage, clicks_url, has_sequential_global, idx_sequential_global
- **sequential_global|family_strict** (24): active_week, clicks_folder, clicks_homepage, clicks_oucontent, clicks_page, clicks_per_site, clicks_resource, clicks_subpage, clicks_total, clicks_url, has_active_reflective, has_sensing_intuitive, has_sequential_global, has_visual_verbal, idx_active_reflective, idx_sensing_intuitive, idx_sequential_global, idx_visual_verbal, n_active_days, n_new_sites, n_repeat_sites, n_sites, n_types_used, repeat_site_ratio

## 6. SHAP (XGBoost, seed 20260928, 20,000 test instances per index)

Protocol: shap.TreeExplainer(model) defaults: tree_path_dependent, no background data, raw margin output (softmax logits); feature score = mean |SHAP| over 20,000 test instances and the 3 classes; group share = sum over the group / sum over all.

### active_reflective

Explained model test macro-F1 0.6358; 233 features; best iteration 329; local-accuracy max error 4.77e-06; output = raw, tree_path_dependent.

Group shares (Table 5 equivalent; `shap_groups_active_reflective.csv`):

| group                    |   share_allclass |   mean_abs_shap_class0 |   mean_abs_shap_class1 |   mean_abs_shap_class2 |   share_excl_rare_type_artefacts |
|:-------------------------|-----------------:|-----------------------:|-----------------------:|-----------------------:|---------------------------------:|
| dimension_activity_types |           0.211  |                 0.2766 |                 0.2473 |                 0.1356 |                           0.2201 |
| assessment_timing        |           0.2052 |                 0.1501 |                 0.1553 |                 0.2788 |                           0.2141 |
| own_lagged_index         |           0.1692 |                 0.2119 |                 0.0403 |                 0.2012 |                           0.1766 |
| other_activity_types     |           0.137  |                 0.1115 |                 0.1719 |                 0.1404 |                           0.0997 |
| static_covariates        |           0.1037 |                 0.088  |                 0.145  |                 0.0952 |                           0.1082 |
| volume_breadth           |           0.0618 |                 0.0518 |                 0.0917 |                 0.0546 |                           0.0645 |
| other_lagged_indices     |           0.0577 |                 0.0518 |                 0.0727 |                 0.0549 |                           0.0602 |
| course_position          |           0.0542 |                 0.0583 |                 0.076  |                 0.0392 |                           0.0566 |

Top 20 features, all classes (`shap_ranking_active_reflective.csv`):

|   rank | feature                                             | group                    |   share_of_total |   mean_abs_shap |
|-------:|:----------------------------------------------------|:-------------------------|-----------------:|----------------:|
|      1 | mean8__n_due_Exam                                   | assessment_timing        |           0.0791 |          0.2149 |
|      2 | cummean__idx_active_reflective                      | own_lagged_index         |           0.0738 |          0.2007 |
|      3 | last__idx_active_reflective                         | own_lagged_index         |           0.0486 |          0.132  |
|      4 | mean8__clicks_forumng                               | dimension_activity_types |           0.0417 |          0.1135 |
|      5 | last__week_norm                                     | course_position          |           0.0392 |          0.1066 |
|      6 | last__clicks_forumng                                | dimension_activity_types |           0.0357 |          0.097  |
|      7 | cummean__clicks_forumng                             | dimension_activity_types |           0.0353 |          0.0958 |
|      8 | mean8__idx_active_reflective                        | own_lagged_index         |           0.0349 |          0.0949 |
|      9 | stat__highest_education_Post Graduate Qualification | static_covariates        |           0.0222 |          0.0604 |
|     10 | delta__clicks_sharedsubpage                         | other_activity_types     |           0.0201 |          0.0548 |
|     11 | cummean__n_sub_TMA                                  | assessment_timing        |           0.0196 |          0.0532 |
|     12 | cummean__n_due_Exam                                 | assessment_timing        |           0.0192 |          0.0523 |
|     13 | last__clicks_sharedsubpage                          | other_activity_types     |           0.0176 |          0.048  |
|     14 | cummean__n_due_TMA                                  | assessment_timing        |           0.015  |          0.0408 |
|     15 | mean8__week_norm                                    | course_position          |           0.0124 |          0.0336 |
|     16 | cummean__clicks_oucontent                           | dimension_activity_types |           0.012  |          0.0326 |
|     17 | mean8__clicks_ouwiki                                | dimension_activity_types |           0.0116 |          0.0314 |
|     18 | delta__clicks_forumng                               | dimension_activity_types |           0.0102 |          0.0278 |
|     19 | stat__age_band_55<=                                 | static_covariates        |           0.0084 |          0.023  |
|     20 | cummean__clicks_resource                            | dimension_activity_types |           0.0083 |          0.0226 |

### sensing_intuitive

Explained model test macro-F1 0.4668; 226 features; best iteration 232; local-accuracy max error 6.20e-06; output = raw, tree_path_dependent.

Group shares (Table 5 equivalent; `shap_groups_sensing_intuitive.csv`):

| group                    |   share_allclass |   mean_abs_shap_class0 |   mean_abs_shap_class1 |   mean_abs_shap_class2 |   share_excl_rare_type_artefacts |
|:-------------------------|-----------------:|-----------------------:|-----------------------:|-----------------------:|---------------------------------:|
| assessment_timing        |           0.259  |                 0.2771 |                 0.2366 |                 0.2691 |                           0.2594 |
| other_activity_types     |           0.1892 |                 0.1777 |                 0.2533 |                 0.1269 |                           0.1881 |
| dimension_activity_types |           0.1881 |                 0.2028 |                 0.181  |                 0.1838 |                           0.1884 |
| volume_breadth           |           0.1017 |                 0.0968 |                 0.112  |                 0.0944 |                           0.1019 |
| course_position          |           0.0922 |                 0.1163 |                 0.0423 |                 0.1281 |                           0.0924 |
| static_covariates        |           0.064  |                 0.0611 |                 0.0729 |                 0.0563 |                           0.0641 |
| own_lagged_index         |           0.0538 |                 0.0278 |                 0.0346 |                 0.0972 |                           0.0539 |
| other_lagged_indices     |           0.0519 |                 0.0404 |                 0.0674 |                 0.0441 |                           0.052  |

Top 20 features, all classes (`shap_ranking_sensing_intuitive.csv`):

|   rank | feature                        | group                    |   share_of_total |   mean_abs_shap |
|-------:|:-------------------------------|:-------------------------|-----------------:|----------------:|
|      1 | last__week_norm                | course_position          |           0.0713 |          0.1368 |
|      2 | cummean__n_sub_CMA             | assessment_timing        |           0.0525 |          0.1007 |
|      3 | mean8__n_due_CMA               | assessment_timing        |           0.0308 |          0.0591 |
|      4 | cummean__clicks_oucontent      | dimension_activity_types |           0.0269 |          0.0516 |
|      5 | cummean__clicks_quiz           | dimension_activity_types |           0.0266 |          0.051  |
|      6 | cummean__n_due_TMA             | assessment_timing        |           0.0244 |          0.0468 |
|      7 | cummean__idx_sensing_intuitive | own_lagged_index         |           0.0238 |          0.0456 |
|      8 | mean8__clicks_externalquiz     | dimension_activity_types |           0.0218 |          0.0418 |
|      9 | cummean__clicks_externalquiz   | dimension_activity_types |           0.0217 |          0.0416 |
|     10 | cummean__n_sub_TMA             | assessment_timing        |           0.0204 |          0.0392 |
|     11 | mean8__clicks_oucontent        | dimension_activity_types |           0.0199 |          0.0382 |
|     12 | last__clicks_quiz              | dimension_activity_types |           0.0177 |          0.0341 |
|     13 | mean8__clicks_quiz             | dimension_activity_types |           0.0158 |          0.0303 |
|     14 | mean8__week_norm               | course_position          |           0.0152 |          0.0292 |
|     15 | last__clicks_oucontent         | dimension_activity_types |           0.0142 |          0.0272 |
|     16 | cummean__n_new_sites           | volume_breadth           |           0.0136 |          0.026  |
|     17 | cummean__days_early_CMA        | assessment_timing        |           0.0135 |          0.026  |
|     18 | cummean__n_due_CMA             | assessment_timing        |           0.0135 |          0.0259 |
|     19 | stat__precourse_clicks         | static_covariates        |           0.0129 |          0.0247 |
|     20 | mean8__days_early_CMA          | assessment_timing        |           0.0115 |          0.0221 |

### sequential_global

Explained model test macro-F1 0.5627; 233 features; best iteration 415; local-accuracy max error 5.48e-06; output = raw, tree_path_dependent.

Group shares (Table 5 equivalent; `shap_groups_sequential_global.csv`):

| group                    |   share_allclass |   mean_abs_shap_class0 |   mean_abs_shap_class1 |   mean_abs_shap_class2 |   share_excl_rare_type_artefacts |
|:-------------------------|-----------------:|-----------------------:|-----------------------:|-----------------------:|---------------------------------:|
| assessment_timing        |           0.2888 |                 0.3308 |                 0.186  |                 0.3004 |                           0.3019 |
| dimension_activity_types |           0.1575 |                 0.114  |                 0.242  |                 0.1591 |                           0.1634 |
| other_activity_types     |           0.1418 |                 0.1536 |                 0.1625 |                 0.1145 |                           0.104  |
| own_lagged_index         |           0.1167 |                 0.1547 |                 0.0744 |                 0.0958 |                           0.122  |
| static_covariates        |           0.1021 |                 0.083  |                 0.1189 |                 0.1152 |                           0.1067 |
| volume_breadth           |           0.0798 |                 0.064  |                 0.1115 |                 0.0796 |                           0.0834 |
| other_lagged_indices     |           0.0666 |                 0.0588 |                 0.0753 |                 0.0709 |                           0.0697 |
| course_position          |           0.0468 |                 0.0411 |                 0.0294 |                 0.0645 |                           0.0489 |

Top 20 features, all classes (`shap_ranking_sequential_global.csv`):

|   rank | feature                                             | group                    |   share_of_total |   mean_abs_shap |
|-------:|:----------------------------------------------------|:-------------------------|-----------------:|----------------:|
|      1 | mean8__n_due_Exam                                   | assessment_timing        |           0.0981 |          0.2696 |
|      2 | cummean__idx_sequential_global                      | own_lagged_index         |           0.0525 |          0.1442 |
|      3 | last__week_norm                                     | course_position          |           0.0362 |          0.0996 |
|      4 | cummean__n_due_Exam                                 | assessment_timing        |           0.0289 |          0.0795 |
|      5 | last__idx_sequential_global                         | own_lagged_index         |           0.0283 |          0.0778 |
|      6 | delta__clicks_sharedsubpage                         | other_activity_types     |           0.0278 |          0.0765 |
|      7 | mean8__idx_sequential_global                        | own_lagged_index         |           0.0255 |          0.0701 |
|      8 | cummean__clicks_oucontent                           | dimension_activity_types |           0.0235 |          0.0646 |
|      9 | stat__highest_education_Post Graduate Qualification | static_covariates        |           0.0201 |          0.0552 |
|     10 | cummean__n_due_TMA                                  | assessment_timing        |           0.0199 |          0.0546 |
|     11 | last__clicks_oucontent                              | dimension_activity_types |           0.0196 |          0.0539 |
|     12 | mean8__n_sub_Exam                                   | assessment_timing        |           0.0179 |          0.0492 |
|     13 | cummean__n_sub_TMA                                  | assessment_timing        |           0.0176 |          0.0482 |
|     14 | last__clicks_sharedsubpage                          | other_activity_types     |           0.0133 |          0.0365 |
|     15 | last__n_sub_TMA                                     | assessment_timing        |           0.0124 |          0.034  |
|     16 | mean8__clicks_url                                   | dimension_activity_types |           0.0123 |          0.0337 |
|     17 | mean8__n_sub_TMA                                    | assessment_timing        |           0.0115 |          0.0316 |
|     18 | last__clicks_url                                    | dimension_activity_types |           0.0107 |          0.0294 |
|     19 | mean8__clicks_oucontent                             | dimension_activity_types |           0.0105 |          0.0289 |
|     20 | cummean__clicks_resource                            | dimension_activity_types |           0.0104 |          0.0285 |

Figures: `shap/fig_shap_beeswarm_active_reflective_class{0,1,2}.png` (one per class, the class is in the title), `shap/fig_shap_bar_allclass_<index>.png`.

## 7. Mapping robustness (10 indices; `robust/table_mapping_robustness.csv`)

XGBoost, persistence, majority and LSTM, 3 seeds, full and family_strict inputs; ICC / change rates are label-only (`results/mapping_variants_reliability.csv`, unaffected by the fixes).

| label_definition   | index                      |   n_test |   icc |   majority_full |   persistence_full |   xgboost_full |   lstm_full |   xgboost_family_strict |   lstm_family_strict |   persistence_over_best |   best_minus_persistence | finding1   | finding2_ratio   | finding2_gap   |
|:-------------------|:---------------------------|---------:|------:|----------------:|-------------------:|---------------:|------------:|------------------------:|---------------------:|------------------------:|-------------------------:|:-----------|:-----------------|:---------------|
| A_nazempour        | naz_input                  |   204858 | 0.281 |           0.181 |              0.461 |          0.541 |       0.541 |                   0.504 |                0.502 |                   0.852 |                    0.08  | True       | False            | True           |
| A_nazempour        | naz_perception             |   204858 | 0.344 |           0.146 |              0.509 |          0.58  |       0.587 |                   0.557 |                0.551 |                   0.868 |                    0.078 | True       | False            | True           |
| A_nazempour        | naz_processing             |   204858 | 0.395 |           0.206 |              0.576 |          0.631 |       0.621 |                   0.541 |                0.531 |                   0.912 |                    0.055 | True       | True             | True           |
| B_ours             | active_reflective          |   177430 | 0.47  |           0.205 |              0.568 |          0.636 |       0.622 |                   0.516 |                0.516 |                   0.893 |                    0.068 | True       | False            | True           |
| B_ours             | sensing_intuitive          |   147170 | 0.452 |           0.268 |              0.418 |          0.476 |       0.496 |                   0.452 |                0.478 |                   0.842 |                    0.078 | True       | False            | True           |
| B_ours             | sequential_global          |   203966 | 0.397 |           0.204 |              0.486 |          0.561 |       0.555 |                   0.505 |                0.507 |                   0.866 |                    0.075 | True       | False            | True           |
| C_datadriven       | dd_G1_vs_G2                |   204827 | 0.192 |           0.324 |              0.363 |          0.374 |       0.358 |                   0.366 |                0.332 |                   0.97  |                    0.011 | True       | True             | True           |
| C_datadriven       | dd_share_G1                |   204858 | 0.178 |           0.413 |              0.598 |          0.659 |       0.664 |                   0.657 |                0.653 |                   0.9   |                    0.066 | True       | True             | True           |
| C_datadriven       | dd_share_G2                |   204858 | 0.192 |           0.445 |              0.612 |          0.665 |       0.644 |                   0.654 |                0.625 |                   0.921 |                    0.053 | True       | True             | True           |
| D_twopole          | consumption_vs_interaction |   204858 | 0.299 |           0.198 |              0.512 |          0.563 |       0.544 |                   0.455 |                0.455 |                   0.909 |                    0.051 | True       | True             | True           |


## 8. Label-shuffle nulls (`robust/nulls.csv`)

| index             | method      |   global |   none |   within_learner |   real_minus_within |   real_minus_global |
|:------------------|:------------|---------:|-------:|-----------------:|--------------------:|--------------------:|
| active_reflective | lstm        | nan      | 0.6216 |         nan      |            nan      |            nan      |
| active_reflective | majority    |   0.2052 | 0.2052 |           0.2052 |              0      |              0      |
| active_reflective | persistence |   0.3305 | 0.5678 |           0.5149 |              0.0529 |              0.2373 |
| active_reflective | xgboost     |   0.3239 | 0.6357 |           0.5865 |              0.0491 |              0.3117 |
| sensing_intuitive | lstm        | nan      | 0.4963 |         nan      |            nan      |            nan      |
| sensing_intuitive | majority    |   0.2684 | 0.2684 |           0.2684 |              0      |              0      |
| sensing_intuitive | persistence |   0.3306 | 0.418  |           0.4063 |              0.0117 |              0.0874 |
| sensing_intuitive | xgboost     |   0.2812 | 0.476  |           0.3963 |              0.0797 |              0.1949 |
| sequential_global | lstm        | nan      | 0.5546 |         nan      |            nan      |            nan      |
| sequential_global | majority    |   0.2045 | 0.2045 |           0.2045 |              0      |              0      |
| sequential_global | persistence |   0.3293 | 0.4856 |           0.4537 |              0.0319 |              0.1563 |
| sequential_global | xgboost     |   0.3287 | 0.5611 |           0.5152 |              0.0459 |              0.2324 |


## 9. Prefix cohort, t >= 8 (`robust/prefix_check.csv`)

| index             | method      |   macro_f1__prefix |   macro_f1_retrospective |   macro_f1_sd__prefix |   macro_f1_sd_retrospective |   n_test__prefix |   n_test_retrospective |   n_train__prefix |   n_train_retrospective |   prefix_minus_retrospective |
|:------------------|:------------|-------------------:|-------------------------:|----------------------:|----------------------------:|-----------------:|-----------------------:|------------------:|------------------------:|-----------------------------:|
| active_reflective | majority    |             0.2119 |                   0.2124 |                0      |                      0      |           136031 |                 140613 |            109724 |                  114011 |                      -0.0005 |
| active_reflective | persistence |             0.5616 |                   0.5623 |                0      |                      0      |           136031 |                 140613 |            109724 |                  114011 |                      -0.0008 |
| active_reflective | xgboost     |             0.6322 |                   0.6303 |                0.0013 |                      0.002  |           136031 |                 140613 |            109724 |                  114011 |                       0.0018 |
| sequential_global | majority    |             0.1346 |                   0.1362 |                0      |                      0      |           157748 |                 163539 |            128642 |                  133768 |                      -0.0017 |
| sequential_global | persistence |             0.5088 |                   0.5046 |                0      |                      0      |           157748 |                 163539 |            128642 |                  133768 |                       0.0042 |
| sequential_global | xgboost     |             0.5725 |                   0.5634 |                0.0084 |                      0.0026 |           157748 |                 163539 |            128642 |                  133768 |                       0.0091 |


## 10. Clustering cost (`cluster_cost/`)

Fit time and memory on PCA-50 active_reflective training rows (`cluster_cost_timing.csv`; each fit in a fresh process; peak_rss = ru_maxrss of that process):

| method   |     n |   seconds |   main_matrix_bytes |   main_matrix_gb |   peak_rss_gb |   rss_before_fit_gb | note                                                             |
|:---------|------:|----------:|--------------------:|-----------------:|--------------:|--------------------:|:-----------------------------------------------------------------|
| spectral |  5000 |      3.45 |    933372           |           0.0009 |         0.413 |               0.212 | affinity nnz=76114 (sparse CSR, float64 data + int32 indices)    |
| dpc      |  5000 |      0.48 |         2e+08       |           0.2    |         1.138 |               0.212 | dense n x n float64 distance matrix (cdist)                      |
| spectral | 10000 |     24.2  |         1.85656e+06 |           0.0019 |         0.955 |               0.214 | affinity nnz=151380 (sparse CSR, float64 data + int32 indices)   |
| dpc      | 10000 |      1.89 |         8e+08       |           0.8    |         3.915 |               0.214 | dense n x n float64 distance matrix (cdist)                      |
| spectral | 20000 |    382.78 |         3.68286e+06 |           0.0037 |         3.659 |               0.219 | affinity nnz=300238 (sparse CSR, float64 data + int32 indices)   |
| dpc      | 20000 |    nan    |       nan           |           3.2    |       nan     |             nan     | NOT RUN: estimated peak 12.8 GB vs 13.5 GB free (or n > --max-n) |
| spectral | 40000 |   2692.57 |         7.28474e+06 |           0.0073 |        10.468 |               0.226 | affinity nnz=593728 (sparse CSR, float64 data + int32 indices)   |
| dpc      | 40000 |    nan    |       nan           |          12.8    |       nan     |             nan     | NOT RUN: estimated peak 51.2 GB vs 17.2 GB free (or n > --max-n) |

Validation macro-F1 vs clustering subsample / SVM size, seed 20260928 (`cluster_cost_subsample_val.csv`):

| pipeline     |   cluster_fit_n |   svm_train_n |     seed |   val_macro_f1 |   seconds |   C |   tune_val_f1 |
|:-------------|----------------:|--------------:|---------:|---------------:|----------:|----:|--------------:|
| kmeans_svm   |            5000 |         10000 | 20260928 |         0.6184 |      82.2 |   1 |        0.6051 |
| kmeans_svm   |           20000 |         10000 | 20260928 |         0.6141 |      81.6 |   1 |        0.6064 |
| kmeans_svm   |            5000 |         20000 | 20260928 |         0.6265 |     158.9 |   1 |        0.6051 |
| fcm_svm      |            5000 |         10000 | 20260928 |         0.618  |      81.9 |   1 |        0.6055 |
| fcm_svm      |           20000 |         10000 | 20260928 |         0.6144 |      81.5 |   1 |        0.6061 |
| fcm_svm      |            5000 |         20000 | 20260928 |         0.6267 |     158.6 |   1 |        0.6055 |
| spectral_svm |            5000 |         10000 | 20260928 |         0.6181 |      85   |   1 |        0.6049 |
| spectral_svm |           20000 |         10000 | 20260928 |         0.6141 |     447.1 |   1 |        0.6062 |
| spectral_svm |            5000 |         20000 | 20260928 |         0.6269 |     161.5 |   1 |        0.6049 |
| dpc_svm      |            5000 |         10000 | 20260928 |         0.618  |      82.2 |   1 |        0.6049 |
| dpc_svm      |           20000 |         10000 | 20260928 |         0.6142 |      92.3 |   1 |        0.6052 |
| dpc_svm      |            5000 |         20000 | 20260928 |         0.6265 |     159.2 |   1 |        0.6049 |

## Figures

- `fig2_macro_f1_persistence.png` (Figure 2; from `table4_main.csv`)
- `fig1_stability_active_reflective.png` (Figure 1 revised; `fig1_summary.json`, `fig1_sampled_learners.csv`)

## Rebuild

```
cd code && WORKERS=2 ./revision1/canon_run_all.sh && .venv/bin/python revision1/canon_analyse.py && .venv/bin/python revision1/canon_robust_tables.py && .venv/bin/python revision1/canon_figures.py && .venv/bin/python revision1/canon_build_doc.py
```

`canon_run_all.sh` runs every job in `revision1/canon_jobs.txt` (Table 4 models, ablations, SHAP, nulls, prefix, mapping robustness) WORKERS at a time, then `canon_cluster_cost.py` alone. Logs: `results/revision1/canonical/logs/`.

Scheduling note: the jobs ran several at a time on a shared machine, so fit times in the run files are not comparable with the submitted fit times. Thread counts affect only speed and floating-point summation order at the last digits. The clustering-cost measurement was run alone.

