# Table 4 (canonical): test = 2014, mean ± sd over 5 seeds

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
