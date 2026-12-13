| metric | LG0 (LightGBM + aug + flag/KNN) | PLG (plain LightGBM) | C_ens | MIX2 |
|---|---|---|---|---|
| clean accuracy | 97.99 | 98.34 | 98.16 | 98.37 |
| sit recall | 94.71 | 96.00 | 95.49 | 95.78 |
| stand recall | 96.16 | 96.74 | 96.06 | 96.82 |
| calib (F1) | 85.06 | 78.54 | 88.74 | 88.21 |
| geometry (F2) | 64.87 | 69.56 | 52.28 | 64.51 |
| noise (F3) | 90.46 | 86.02 | 92.06 | 92.67 |
| missing (F4) | 85.68 | 66.80 | 86.72 | 87.06 |
| impulse (F5) | 95.16 | 95.93 | 86.09 | 94.90 |
| **mean F1-F5** | 84.25 | 79.37 | 81.18 | 85.47 |
| F6 (seen, descriptive) | 94.41 | 92.71 | 95.20 | 95.65 |
| p5 (worst 5% cells) | 50.28 | 45.49 | 14.31 | 48.70 |

McNemar clean, PLG vs LG0 (only PLG right / only LG0 right): s0: 72/44, p=0.0118; s1: 79/52, p=0.0227; s2: 74/52, p=0.0609
McNemar clean, C_ens vs LG0 (only C_ens right / only LG0 right): s0: 72/56, p=0.185; s1: 68/57, p=0.371; s2: 65/55, p=0.411
Per-seed clean LG0: 98.00, 97.95, 98.02
