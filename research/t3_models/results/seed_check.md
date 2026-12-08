# T3 seed check of the three finalists

5 seeds (augmentation seed and model random_state both change; seed 0 = the tuning run). Stress: 13 scenarios x 10 stress seeds x 2 directions. Deltas are paired (same seed) vs R0.

| model | clean mean ± sd | stress mean ± sd | p5 mean ± sd | Δclean vs R0 | Δmean vs R0 | Δp5 vs R0 (min..max) | verdicts vs R0 per seed |
|---|---|---|---|---|---|---|---|
| R0 T2 baseline | 97.87 ± 0.12 | 93.50 ± 0.13 | 75.54 ± 0.66 | — | — | — | reference |
| fast: lr 0.2, 50 trees | 97.76 ± 0.08 | 93.24 ± 0.07 | 75.63 ± 0.44 | -0.11 | -0.26 | +0.09 (-0.41..+0.87) | EQUIV (p=0.72), EQUIV (p=1.00), EQUIV (p=0.11), WORSE (p=0.06), WORSE (p=0.41) |
| balanced: depth 4, max_bins 64, 100 trees | 97.87 ± 0.11 | 93.94 ± 0.15 | 77.60 ± 0.49 | -0.00 | +0.44 | +2.06 (+1.32..+3.03) | ADOPT (p=0.66), ADOPT (p=0.68), ADOPT (p=0.18), ADOPT (p=0.53), ADOPT (p=0.48) |
| robust: depth 4, max_features 0.3, 250 trees | 98.00 ± 0.13 | 94.42 ± 0.13 | 78.47 ± 0.25 | +0.13 | +0.92 | +2.93 (+2.62..+3.92) | ADOPT (p=0.83), ADOPT (p=0.42), ADOPT (p=0.52), ADOPT (p=0.18), WORSE (p=0.02) |

Per seed (clean / stress mean / p5):

- R0 T2 baseline: s0 97.92/93.61/75.51; s1 97.73/93.27/74.41; s2 97.97/93.54/75.91; s3 97.96/93.54/75.96; s4 97.77/93.53/75.91
- fast: lr 0.2, 50 trees: s0 97.86/93.35/75.10; s1 97.71/93.23/75.28; s2 97.79/93.26/76.15; s3 97.75/93.16/75.74; s4 97.66/93.19/75.90
- balanced: depth 4, max_bins 64, 100 trees: s0 97.85/93.72/76.83; s1 97.79/93.92/77.44; s2 97.78/93.91/77.70; s3 98.06/94.00/77.99; s4 97.86/94.12/78.02
- robust: depth 4, max_features 0.3, 250 trees: s0 97.88/94.25/78.13; s1 97.85/94.31/78.33; s2 98.07/94.53/78.57; s3 98.14/94.54/78.76; s4 98.07/94.45/78.58
