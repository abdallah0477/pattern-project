# T3 RBF-SVM confirmation vs HGB (3 seeds, full stress)

SVM: C = 2^3, gamma = 2^-8, input clip +-2, aug mix0.5; support vectors per fold (seed 0): A->B 5187, B->A 4783.
HGB: depth 4, 7 leaves, min_leaf 100, max_features 0.3, lr 0.2, 250 trees, same augmented data.
Stress 13 x 10 seeds x 2 directions; held-out noise H1-H3 x 10 seeds x 2 directions. mean ± sd over seeds.

| model | clean | clean A->B | clean B->A | stress mean | stress p5 | held-out noise | held-out p5 | sit/stand recall |
|---|---|---|---|---|---|---|---|---|
| HGB | 97.96 ± 0.08 | 97.85 | 98.06 | 95.18 ± 0.01 | 84.70 ± 0.09 | 94.03 | 93.06 | 95.2/95.4 |
| SVM | 97.91 ± 0.04 | 97.86 | 97.95 | 95.03 ± 0.06 | 86.80 ± 0.17 | 93.52 | 92.79 | 95.4/94.6 |

McNemar SVM vs HGB per seed (SVM right & HGB wrong / the reverse): s0: 72/71, p=1.000; s1: 63/64, p=1.000; s2: 61/72, p=0.386
Prediction agreement SVM vs HGB: 98.13% (room for an ensemble = disagreements).

## Per scenario (mean over seeds)

| scenario | HGB | SVM |
|---|---|---|
| S2 gain | 97.6 | 97.4 |
| S3 gain+offset | 96.9 | 96.3 |
| S4 block gain | 98.0 | 97.9 |
| S5 noise 0.1 | 97.3 | 96.9 |
| S5 noise 0.3 | 95.3 | 94.8 |
| S5 noise 0.5 | 92.9 | 92.6 |
| S5 noise 1.0 | 84.5 | 86.6 |
| S6 spikes 0.01 | 97.0 | 96.6 |
| S6 spikes 0.05 | 90.7 | 89.6 |
| S7 1 cell | 97.9 | 97.9 |
| S7 5 cells | 97.8 | 97.8 |
| S7 1 window | 96.9 | 96.8 |
| S7 3 windows | 94.5 | 94.2 |

## Single-row latency (µs, median of 500, 1 thread; raw row -> transform_row -> predict)

- HGB sklearn predict: 7739
- SVM sklearn predict: 1459
- SVM FastSVC float64: 828
- SVM FastSVC float32: 632
- float32 agreement with sklearn (2000 rows): 100.00%
