# EPM replication (macro-F1, mean over 3 seeds of 5-fold student-grouped CV)

Vahdat et al. (2015) Educational Process Mining: 115 students and 520 student-sessions in total; the reliability columns use all of them, and the forecasting columns use the `n_students` / `n_instances` shown, i.e. the students with at least two observed sessions followed by a consecutive one. CIs are a student-clustered bootstrap (2,000 resamples) of the seed-0 out-of-fold predictions. No sequence model is fitted; see epm_forecast.py for why.

| construction   | index             |   n_students |   n_instances |   icc |   lag1_within_learner_r |   session_change_rate |   share_learners_changing_once |   majority_f1 |   persistence_f1 |   logreg_f1 |   gbm_f1 |   gbm_ci_low |   gbm_ci_high |   persistence_over_best_ratio | finding1_instability   | finding2_persistence_competitive   |
|:---------------|:------------------|-------------:|--------------:|------:|------------------------:|----------------------:|-------------------------------:|--------------:|-----------------:|------------:|---------:|-------------:|--------------:|------------------------------:|:-----------------------|:-----------------------------------|
| count          | active_reflective |           93 |           289 | 0.36  |                  -0.297 |                 0.653 |                          0.898 |         0.226 |            0.306 |       0.483 |    0.506 |        0.468 |         0.571 |                         0.604 | True                   | False                              |
| count          | sensing_intuitive |           93 |           289 | 0.288 |                  -0.222 |                 0.603 |                          0.949 |         0.197 |            0.384 |       0.392 |    0.387 |        0.342 |         0.454 |                         0.98  | True                   | True                               |
| count          | sequential_global |           93 |           289 | 0.346 |                  -0.274 |                 0.637 |                          0.908 |         0.207 |            0.347 |       0.38  |    0.384 |        0.331 |         0.454 |                         0.903 | True                   | True                               |
| time           | active_reflective |           93 |           289 | 0.283 |                  -0.215 |                 0.645 |                          0.908 |         0.206 |            0.393 |       0.508 |    0.524 |        0.482 |         0.582 |                         0.75  | True                   | False                              |
| time           | sensing_intuitive |           93 |           289 | 0.19  |                  -0.216 |                 0.655 |                          0.959 |         0.198 |            0.31  |       0.395 |    0.43  |        0.369 |         0.495 |                         0.722 | True                   | False                              |
| time           | sequential_global |           93 |           289 | 0.316 |                  -0.3   |                 0.629 |                          0.949 |         0.213 |            0.352 |       0.361 |    0.371 |        0.315 |         0.421 |                         0.949 | True                   | True                               |

## Count-based vs time-based indices

| index             |   n |   pearson_r |   spearman_r |   mean_count |   mean_time |   mean_abs_difference |
|:------------------|----:|------------:|-------------:|-------------:|------------:|----------------------:|
| active_reflective | 520 |       0.462 |        0.435 |        0.725 |       0.766 |                 0.121 |
| sensing_intuitive | 520 |       0.677 |        0.767 |        0.729 |       0.914 |                 0.196 |
| sequential_global | 520 |       0.948 |        0.949 |       -0.127 |      -0.169 |                 0.14  |
