# T2 report experiments (E5, E9, E10)

## E5 stability of the artifact rules

Noise rule (class-5 var − class-0 var > 5), per device on its own and on 50 bootstraps of each device; offset rule (|mean_A − mean_B| > 3 pooled sd) on 50 bootstrap pairs.

| rule | runs | columns flagged (min/median/max) | flagged range in run 1 | Nogueira Φ |
|---|---|---|---|---|
| noise | 102 | 201/201/201 | 65-265 (A only); B only flags 201 cols, identical to A: True | 1.0000 |
| offset | 50 | 121/121/121 | 15-135 | 1.0000 |

## E9 grouped permutation importance (HGB, P3e; 19 windows of 20 kept columns)

Accuracy drop when one window's columns are permuted jointly across rows (5 repeats), on the held-out device and, for comparison, on the training device itself (in-sample).

| window | columns | drop held-out A->B | drop held-out B->A | drop in-sample (A->B model) |
|---|---|---|---|---|
| 0 | 15-34 | -0.07 ± 0.08 | 0.17 ± 0.08 | 0.00 |
| 1 | 35-54 | 2.67 ± 0.27 | 9.50 ± 0.28 | 1.32 |
| 2 | 55-64 | 1.05 ± 0.11 | 1.73 ± 0.17 | 0.09 |
| 3 | 0-270 | 0.60 ± 0.04 | 0.17 ± 0.06 | 0.03 |
| 4 | 271-290 | -0.06 ± 0.07 | 0.19 ± 0.07 | 0.02 |
| 5 | 291-310 | 0.16 ± 0.11 | 0.58 ± 0.12 | 0.08 |
| 6 | 311-330 | 0.25 ± 0.12 | 0.29 ± 0.04 | 0.02 |
| 7 | 331-350 | 0.10 ± 0.07 | 0.07 ± 0.06 | 0.00 |
| 8 | 351-370 | 0.41 ± 0.09 | 0.49 ± 0.05 | 0.02 |
| 9 | 371-390 | 0.06 ± 0.05 | 0.05 ± 0.05 | 0.02 |
| 10 | 391-410 | 0.12 ± 0.08 | 0.07 ± 0.07 | 0.00 |
| 11 | 411-430 | 0.58 ± 0.26 | 0.29 ± 0.08 | 0.02 |
| 12 | 431-450 | 1.50 ± 0.09 | 1.36 ± 0.15 | 0.33 |
| 13 | 451-470 | 1.20 ± 0.11 | 0.98 ± 0.19 | 0.19 |
| 14 | 471-490 | 0.55 ± 0.10 | 0.31 ± 0.08 | 0.03 |
| 15 | 491-510 | 0.56 ± 0.11 | 0.54 ± 0.13 | 0.16 |
| 16 | 511-530 | 0.22 ± 0.13 | 0.33 ± 0.12 | 0.03 |
| 17 | 531-550 | 0.23 ± 0.06 | 0.12 ± 0.09 | 0.02 |
| 18 | 551-560 | 22.42 ± 0.34 | 0.25 ± 0.09 | 20.36 |

## E10 single-row latency (µs, 1000 rows of device B, after 50 warm-up calls; A->B models)

| stage | setting | median | p95 |
|---|---|---|---|
| read_sample (disk I/O; outside the timer) | default threads | 19625 | 20260 |
| transform_row | default threads | 375 | 383 |
| LR numpy argmax(z@W+b) | default threads | 3 | 3 |
| LR sklearn predict | default threads | 36 | 37 |
| HGB sklearn predict | threads=default, assume_finite=False | 6871 | 7061 |
| HGB sklearn predict | threads=default, assume_finite=True | 6876 | 6993 |
| HGB sklearn predict | threads=1, assume_finite=False | 5310 | 5392 |
| HGB sklearn predict | threads=1, assume_finite=True | 5287 | 5358 |

LR numpy path agrees with sklearn predict on 100.00% of rows. HGB n_iter_ = 196.
