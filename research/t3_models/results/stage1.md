# T3 stage 1: how many trees (early-stopping policy)

Reference: **R0 T2 baseline (auto ES)**: clean 97.92, stress mean 93.61, p5 75.51, latency 4758 µs

Stress: 13 scenarios x 10 seeds x 2 directions. Latency: median single-row predict, 1 thread.

| candidate | clean A->B | clean B->A | clean avg | McNemar vs ref (b/c) | stress mean | stress p5 | stress worst | sit/stand recall | latency µs (1 thr) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 T2 baseline (auto ES) (ref) | 97.81 | 98.03 | 97.92 | — | 93.61 | 75.51 | 73.59 | 95.2/96.2 | 4758 | reference |
| (a) no ES @25 | 96.87 | 96.92 | 96.89 | 23/97, p=0.000 | 91.04 | 69.20 | 67.16 | 93.2/95.0 | 761 | WORSE |
| (a) no ES @50 | 97.45 | 97.64 | 97.54 | 25/52, p=0.003 | 92.63 | 72.95 | 71.07 | 94.6/95.7 | 1474 | WORSE |
| (a) no ES @75 | 97.50 | 97.86 | 97.68 | 23/40, p=0.043 | 93.11 | 74.63 | 72.73 | 94.6/95.6 | 2190 | WORSE |
| (a) no ES @100 | 97.64 | 98.03 | 97.84 | 27/33, p=0.519 | 93.35 | 75.05 | 73.45 | 94.7/96.1 | 2922 | EQUIV |
| (a) no ES @150 | 97.86 | 98.09 | 97.97 | 26/22, p=0.665 | 93.63 | 75.64 | 73.90 | 95.1/96.3 | 4299 | EQUIV |
| (a) no ES @200 | 97.92 | 98.09 | 98.00 | 26/20, p=0.461 | 93.73 | 75.61 | 73.87 | 95.2/96.4 | 5809 | EQUIV |
| (a) no ES @250 | 97.86 | 98.06 | 97.96 | 26/23, p=0.775 | 93.76 | 75.56 | 73.59 | 95.2/96.3 | 7145 | EQUIV |
| (a) no ES @300 | 97.78 | 98.03 | 97.91 | 26/27, p=1.000 | 93.77 | 75.61 | 73.40 | 95.0/96.0 | 8515 | EQUIV |
| (a) no ES @400 | 97.81 | 98.11 | 97.96 | 26/23, p=0.775 | 93.79 | 75.55 | 73.18 | 95.1/96.3 | 11375 | EQUIV |
| (a) no ES @500 | 97.81 | 98.14 | 97.97 | 26/22, p=0.665 | 93.80 | 75.55 | 73.23 | 95.2/96.3 | 14131 | EQUIV |
| (a) no ES @600 | 97.81 | 98.14 | 97.97 | 26/22, p=0.665 | 93.80 | 75.50 | 73.31 | 95.2/96.3 | 16792 | EQUIV |
| (b) grouped ES, patience 10 | 97.39 | 97.78 | 97.59 | 20/44, p=0.004 | 92.97 | 73.89 | 72.54 | 94.4/95.7 | 2389 | WORSE |
| (b) grouped ES, patience 30 | 97.56 | 97.86 | 97.71 | 23/38, p=0.072 | 93.17 | 74.53 | 73.40 | 94.4/95.9 | 2838 | WORSE |

**Selection:** (a) no ES @100 (EQUIV and >= 20% faster: fastest equivalent candidate)

R0 stopped at n_iter_ = {'A->B': 169, 'B->A': 100} (auto early stopping on a random 10% of the augmented rows).
(c) best checkpoint of (a) by clean accuracy (ties: stress mean): **(a) no ES @200** (chosen on the held-out device, so it is a model-selection result, not an unbiased estimate).
(b) grouped ES, patience 10: stopped at {'A->B': 80, 'B->A': 82}
(b) grouped ES, patience 30: stopped at {'A->B': 100, 'B->A': 102}
