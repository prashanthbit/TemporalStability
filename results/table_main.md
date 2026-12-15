# Main results (mean ± std over seeds, test = 2014 presentations)

## active_reflective

| target            | method       |   n_seeds | macro_f1      | bacc          | kappa         | acc           |
|:------------------|:-------------|----------:|:--------------|:--------------|:--------------|:--------------|
| active_reflective | majority     |         5 | 0.205 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.445 ± 0.000 |
| active_reflective | persistence  |         5 | 0.568 ± 0.000 | 0.563 ± 0.000 | 0.361 ± 0.000 | 0.600 ± 0.000 |
| active_reflective | logreg       |         5 | 0.565 ± 0.000 | 0.575 ± 0.000 | 0.353 ± 0.000 | 0.577 ± 0.000 |
| active_reflective | rf           |         5 | 0.610 ± 0.002 | 0.616 ± 0.002 | 0.426 ± 0.003 | 0.630 ± 0.002 |
| active_reflective | xgboost      |         5 | 0.635 ± 0.001 | 0.636 ± 0.001 | 0.457 ± 0.002 | 0.653 ± 0.001 |
| active_reflective | kmeans_svm   |         5 | 0.505 ± 0.007 | 0.519 ± 0.006 | 0.272 ± 0.011 | 0.520 ± 0.010 |
| active_reflective | fcm_svm      |         5 | 0.507 ± 0.007 | 0.521 ± 0.005 | 0.276 ± 0.010 | 0.523 ± 0.010 |
| active_reflective | spectral_svm |         5 | 0.511 ± 0.003 | 0.525 ± 0.005 | 0.282 ± 0.008 | 0.529 ± 0.006 |
| active_reflective | dpc_svm      |         5 | 0.512 ± 0.008 | 0.525 ± 0.006 | 0.283 ± 0.012 | 0.529 ± 0.011 |
| active_reflective | lstm         |         5 | 0.621 ± 0.003 | 0.623 ± 0.002 | 0.436 ± 0.004 | 0.639 ± 0.004 |
| active_reflective | transformer  |         5 | 0.622 ± 0.005 | 0.623 ± 0.003 | 0.437 ± 0.006 | 0.639 ± 0.005 |

## sensing_intuitive

| target            | method       |   n_seeds | macro_f1      | bacc          | kappa         | acc           |
|:------------------|:-------------|----------:|:--------------|:--------------|:--------------|:--------------|
| sensing_intuitive | majority     |         5 | 0.257 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.629 ± 0.000 |
| sensing_intuitive | persistence  |         5 | 0.421 ± 0.000 | 0.419 ± 0.000 | 0.179 ± 0.000 | 0.606 ± 0.000 |
| sensing_intuitive | logreg       |         5 | 0.389 ± 0.000 | 0.391 ± 0.000 | 0.172 ± 0.000 | 0.617 ± 0.000 |
| sensing_intuitive | rf           |         5 | 0.444 ± 0.000 | 0.451 ± 0.000 | 0.326 ± 0.001 | 0.700 ± 0.000 |
| sensing_intuitive | xgboost      |         5 | 0.466 ± 0.001 | 0.467 ± 0.001 | 0.346 ± 0.002 | 0.703 ± 0.001 |
| sensing_intuitive | kmeans_svm   |         5 | 0.397 ± 0.003 | 0.398 ± 0.002 | 0.160 ± 0.006 | 0.626 ± 0.003 |
| sensing_intuitive | fcm_svm      |         5 | 0.396 ± 0.005 | 0.397 ± 0.003 | 0.160 ± 0.007 | 0.627 ± 0.003 |
| sensing_intuitive | spectral_svm |         5 | 0.397 ± 0.003 | 0.398 ± 0.002 | 0.160 ± 0.006 | 0.626 ± 0.002 |
| sensing_intuitive | dpc_svm      |         5 | 0.396 ± 0.004 | 0.397 ± 0.003 | 0.161 ± 0.007 | 0.627 ± 0.003 |
| sensing_intuitive | lstm         |         5 | 0.502 ± 0.002 | 0.526 ± 0.004 | 0.314 ± 0.004 | 0.625 ± 0.006 |
| sensing_intuitive | transformer  |         5 | 0.493 ± 0.005 | 0.525 ± 0.005 | 0.299 ± 0.007 | 0.608 ± 0.007 |

## sequential_global

| target            | method       |   n_seeds | macro_f1      | bacc          | kappa         | acc           |
|:------------------|:-------------|----------:|:--------------|:--------------|:--------------|:--------------|
| sequential_global | majority     |         5 | 0.204 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.442 ± 0.000 |
| sequential_global | persistence  |         5 | 0.486 ± 0.000 | 0.486 ± 0.000 | 0.250 ± 0.000 | 0.530 ± 0.000 |
| sequential_global | logreg       |         5 | 0.496 ± 0.000 | 0.512 ± 0.000 | 0.278 ± 0.000 | 0.534 ± 0.000 |
| sequential_global | rf           |         5 | 0.545 ± 0.001 | 0.545 ± 0.001 | 0.329 ± 0.001 | 0.568 ± 0.001 |
| sequential_global | xgboost      |         5 | 0.559 ± 0.003 | 0.560 ± 0.002 | 0.352 ± 0.004 | 0.583 ± 0.003 |
| sequential_global | kmeans_svm   |         5 | 0.463 ± 0.002 | 0.473 ± 0.002 | 0.209 ± 0.003 | 0.478 ± 0.002 |
| sequential_global | fcm_svm      |         5 | 0.464 ± 0.002 | 0.475 ± 0.002 | 0.212 ± 0.003 | 0.480 ± 0.003 |
| sequential_global | spectral_svm |         5 | 0.461 ± 0.004 | 0.472 ± 0.003 | 0.208 ± 0.004 | 0.478 ± 0.003 |
| sequential_global | dpc_svm      |         5 | 0.463 ± 0.002 | 0.476 ± 0.006 | 0.214 ± 0.009 | 0.482 ± 0.005 |
| sequential_global | lstm         |         5 | 0.556 ± 0.002 | 0.555 ± 0.001 | 0.341 ± 0.002 | 0.574 ± 0.001 |
| sequential_global | transformer  |         5 | 0.554 ± 0.001 | 0.554 ± 0.002 | 0.340 ± 0.002 | 0.573 ± 0.002 |

## visual_verbal

| target        | method      |   n_seeds | macro_f1      | bacc          | kappa         | acc           |
|:--------------|:------------|----------:|:--------------|:--------------|:--------------|:--------------|
| visual_verbal | majority    |         5 | 0.331 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.989 ± 0.000 |
| visual_verbal | persistence |         5 | 0.384 ± 0.000 | 0.374 ± 0.000 | 0.139 ± 0.000 | 0.984 ± 0.000 |
| visual_verbal | logreg      |         5 | 0.329 ± 0.000 | 0.337 ± 0.000 | 0.004 ± 0.000 | 0.938 ± 0.000 |
| visual_verbal | rf          |         5 | 0.332 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.001 | 0.989 ± 0.000 |
| visual_verbal | xgboost     |         5 | 0.350 ± 0.003 | 0.343 ± 0.001 | 0.049 ± 0.007 | 0.989 ± 0.000 |
| visual_verbal | lstm        |         5 | 0.356 ± 0.008 | 0.518 ± 0.008 | 0.097 ± 0.006 | 0.897 ± 0.011 |
| visual_verbal | transformer |         5 | 0.351 ± 0.009 | 0.522 ± 0.008 | 0.095 ± 0.017 | 0.886 ± 0.024 |

# Feature-family separation ablations

| target                            | method      |   n_seeds | macro_f1      | bacc          | kappa         | acc           |
|:----------------------------------|:------------|----------:|:--------------|:--------------|:--------------|:--------------|
| family | active_reflective        | majority    |         5 | 0.205 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.445 ± 0.000 |
| family | active_reflective        | persistence |         5 | 0.568 ± 0.000 | 0.563 ± 0.000 | 0.361 ± 0.000 | 0.600 ± 0.000 |
| family | active_reflective        | logreg      |         5 | 0.544 ± 0.000 | 0.555 ± 0.000 | 0.323 ± 0.000 | 0.561 ± 0.000 |
| family | active_reflective        | xgboost     |         5 | 0.578 ± 0.004 | 0.586 ± 0.003 | 0.372 ± 0.005 | 0.592 ± 0.004 |
| family | active_reflective        | lstm        |         5 | 0.611 ± 0.004 | 0.612 ± 0.003 | 0.418 ± 0.005 | 0.628 ± 0.005 |
| family | sensing_intuitive        | majority    |         5 | 0.257 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.629 ± 0.000 |
| family | sensing_intuitive        | persistence |         5 | 0.421 ± 0.000 | 0.419 ± 0.000 | 0.179 ± 0.000 | 0.606 ± 0.000 |
| family | sensing_intuitive        | logreg      |         5 | 0.361 ± 0.000 | 0.371 ± 0.000 | 0.125 ± 0.000 | 0.604 ± 0.000 |
| family | sensing_intuitive        | xgboost     |         5 | 0.451 ± 0.001 | 0.452 ± 0.001 | 0.314 ± 0.002 | 0.692 ± 0.001 |
| family | sensing_intuitive        | lstm        |         5 | 0.486 ± 0.004 | 0.513 ± 0.006 | 0.285 ± 0.008 | 0.610 ± 0.013 |
| family | sequential_global        | majority    |         5 | 0.204 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.442 ± 0.000 |
| family | sequential_global        | persistence |         5 | 0.486 ± 0.000 | 0.486 ± 0.000 | 0.250 ± 0.000 | 0.530 ± 0.000 |
| family | sequential_global        | logreg      |         5 | 0.484 ± 0.000 | 0.502 ± 0.000 | 0.260 ± 0.000 | 0.519 ± 0.000 |
| family | sequential_global        | xgboost     |         5 | 0.541 ± 0.001 | 0.541 ± 0.001 | 0.321 ± 0.002 | 0.563 ± 0.001 |
| family | sequential_global        | lstm        |         5 | 0.560 ± 0.001 | 0.559 ± 0.002 | 0.354 ± 0.003 | 0.586 ± 0.003 |
| family_strict | active_reflective | logreg      |         5 | 0.433 ± 0.000 | 0.475 ± 0.000 | 0.184 ± 0.000 | 0.436 ± 0.000 |
| family_strict | active_reflective | xgboost     |         5 | 0.516 ± 0.001 | 0.530 ± 0.001 | 0.282 ± 0.001 | 0.526 ± 0.001 |
| family_strict | active_reflective | lstm        |         5 | 0.516 ± 0.003 | 0.526 ± 0.004 | 0.281 ± 0.005 | 0.529 ± 0.004 |
| family_strict | sensing_intuitive | logreg      |         5 | 0.348 ± 0.000 | 0.360 ± 0.000 | 0.103 ± 0.000 | 0.595 ± 0.000 |
| family_strict | sensing_intuitive | xgboost     |         5 | 0.440 ± 0.001 | 0.446 ± 0.000 | 0.306 ± 0.001 | 0.687 ± 0.001 |
| family_strict | sensing_intuitive | lstm        |         5 | 0.481 ± 0.004 | 0.501 ± 0.005 | 0.277 ± 0.006 | 0.612 ± 0.006 |
| family_strict | sequential_global | logreg      |         5 | 0.407 ± 0.000 | 0.435 ± 0.000 | 0.151 ± 0.000 | 0.434 ± 0.000 |
| family_strict | sequential_global | xgboost     |         5 | 0.507 ± 0.001 | 0.507 ± 0.001 | 0.273 ± 0.001 | 0.535 ± 0.001 |
| family_strict | sequential_global | lstm        |         5 | 0.508 ± 0.001 | 0.509 ± 0.001 | 0.273 ± 0.002 | 0.530 ± 0.003 |
