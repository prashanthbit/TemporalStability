# Family ablations (canonical), macro-F1 mean ± sd over 5 seeds; difference vs persistence = learner-clustered bootstrap (2000), 95% CI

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