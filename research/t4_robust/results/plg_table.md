| metric | C_ens | RF1 | K1 | PLG (LightGBM) | MIX (C_ens+LGBM) |
|---|---|---|---|---|---|
| clean accuracy | 98.16 | 98.02 | 98.59 | 98.34 | 98.67 |
| sit recall | 95.49 | 95.14 | 96.99 | 96.00 | 96.64 |
| stand recall | 96.06 | 95.88 | 96.26 | 96.74 | 97.10 |
| unseen calib (F1) | 88.74 | 87.75 | 92.88 | 78.54 | 84.72 |
| unseen geometry (F2) | 52.28 | 52.48 | 61.60 | 69.56 | 68.10 |
| unseen noise (F3) | 92.06 | 91.28 | 95.80 | 86.02 | 90.05 |
| unseen missing (F4) | 86.72 | 86.53 | 91.18 | 66.80 | 77.09 |
| unseen impulse (F5) | 86.09 | 85.59 | 92.15 | 95.93 | 96.32 |
| **mean F1-F5** | 81.18 | 80.73 | 86.72 | 79.37 | 83.25 |
| sealed F6 | 95.20 | 94.89 | 97.53 | 92.71 | 94.83 |
| p5 (worst 5% cells) | 14.31 | 13.97 | 29.68 | 45.49 | 49.39 |

McNemar clean, C_ens vs PLG per seed (b = only C_ens right / c = only PLG right): s0: 54/66, p=0.315; s1: 65/81, p=0.214; s2: 63/75, p=0.349
Per-seed clean PLG: 98.39, 98.32, 98.32

MIX: Ens part reproduces stored C_ens clean predictions: True
McNemar clean, C_ens vs MIX per seed (b = only C_ens right / c = only MIX right): s0: 22/57, p=0.000103; s1: 23/67, p=3.8e-06; s2: 29/61, p=0.000973

**Addendum-8 verdict: not adopted** (fails m3, m4)
