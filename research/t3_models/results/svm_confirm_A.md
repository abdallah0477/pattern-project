# T3 RBF-SVM confirmation vs HGB (3 seeds, full stress)

SVM: C = 2^1, gamma = 2^-7.5, input clip +-1.5, aug mix0.5; support vectors per fold (seed 0): A->B 5440, B->A 5072.
HGB: depth 4, 7 leaves, min_leaf 100, max_features 0.3, lr 0.2, 250 trees, same augmented data.
Stress 13 x 10 seeds x 2 directions; held-out noise H1-H3 x 10 seeds x 2 directions. mean ± sd over seeds.

| model | clean | clean A->B | clean B->A | stress mean | stress p5 | held-out noise | held-out p5 | sit/stand recall |
|---|---|---|---|---|---|---|---|---|
| HGB | 97.96 ± 0.08 | 97.85 | 98.06 | 95.18 ± 0.01 | 84.70 ± 0.09 | 94.03 | 93.06 | 95.2/95.4 |
| SVM | 97.74 ± 0.05 | 97.62 | 97.85 | 95.07 ± 0.03 | 86.98 ± 0.14 | 93.77 | 93.04 | 94.4/94.6 |

McNemar SVM vs HGB per seed (SVM right & HGB wrong / the reverse): s0: 64/73, p=0.494; s1: 49/69, p=0.080; s2: 55/73, p=0.133
Prediction agreement SVM vs HGB: 98.22% (room for an ensemble = disagreements).

## Per scenario (mean over seeds)

| scenario | HGB | SVM |
|---|---|---|
| S2 gain | 97.6 | 97.3 |
| S3 gain+offset | 96.9 | 96.3 |
| S4 block gain | 98.0 | 97.7 |
| S5 noise 0.1 | 97.3 | 96.8 |
| S5 noise 0.3 | 95.3 | 94.8 |
| S5 noise 0.5 | 92.9 | 92.9 |
| S5 noise 1.0 | 84.5 | 86.7 |
| S6 spikes 0.01 | 97.0 | 96.6 |
| S6 spikes 0.05 | 90.7 | 90.3 |
| S7 1 cell | 97.9 | 97.7 |
| S7 5 cells | 97.8 | 97.6 |
| S7 1 window | 96.9 | 96.7 |
| S7 3 windows | 94.5 | 94.3 |

## Single-row latency (µs, median of 500, 1 thread; raw row -> transform_row -> predict)

- HGB sklearn predict: 7598
- SVM sklearn predict: 1524
- SVM FastSVC float64: 840
- SVM FastSVC float32: 635
- float32 agreement with sklearn (2000 rows): 100.00%
