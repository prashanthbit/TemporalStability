# Label-shuffle nulls (B_ours labels, 3 seeds)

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
