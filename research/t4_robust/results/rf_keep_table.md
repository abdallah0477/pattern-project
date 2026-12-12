
### RF1 vs C_ens (ens, 3 aug seeds, both directions)

| metric | C_ens | RF1 | diff |
|---|---|---|---|
| clean | 98.16 | 98.02 | -0.14 |
| sit recall | 95.49 | 95.14 | -0.35 |
| stand recall | 96.06 | 95.88 | -0.18 |
| U calib | 88.74 | 87.75 | -0.99 |
| U geometry | 52.28 | 52.48 | +0.20 |
| U noise | 92.06 | 91.28 | -0.78 |
| U missing | 86.72 | 86.53 | -0.18 |
| U impulse | 86.09 | 85.59 | -0.50 |
| U sealed | 95.20 | 94.89 | -0.30 |
| LOFO mean | 81.18 | 80.73 | -0.45 |
| p5 | 14.31 | 13.97 | -0.34 |
| sit<->stand errors (seeds) | 100/113/103 | 108/114/110 | |

McNemar per seed (b = only C_ens right, c = only RF1 right): s0: 26/12, p=0.0336; s1: 24/17, p=0.349; s2: 22/12, p=0.121
Per-seed clean: 98.03 (ref 98.22), 98.00 (ref 98.10), 98.02 (ref 98.16)

**Addendum-4 verdict: not adopted** (fails r1r3r4)

### K1 vs C_ens (ens, 3 aug seeds, both directions)

| metric | C_ens | K1 | diff |
|---|---|---|---|
| clean | 98.16 | 98.59 | +0.43 |
| sit recall | 95.49 | 96.99 | +1.50 |
| stand recall | 96.06 | 96.26 | +0.20 |
| U calib | 88.74 | 92.88 | +4.14 |
| U geometry | 52.28 | 61.60 | +9.32 |
| U noise | 92.06 | 95.80 | +3.74 |
| U missing | 86.72 | 91.18 | +4.46 |
| U impulse | 86.09 | 92.15 | +6.05 |
| U sealed | 95.20 | 97.53 | +2.33 |
| LOFO mean | 81.18 | 86.72 | +5.54 |
| p5 | 14.31 | 29.68 | +15.37 |
| sit<->stand errors (seeds) | 100/113/103 | 81/83/92 | |

McNemar per seed (b = only C_ens right, c = only K1 right): s0: 44/74, p=0.00733; s1: 40/77, p=0.0008; s2: 47/74, p=0.0177
Per-seed clean: 98.64 (ref 98.22), 98.61 (ref 98.10), 98.53 (ref 98.16)

Shortcut-break tests on the clean held-out device (full model):

| test | C_ens (never reads 65-265) | K1 | K1 drop vs its clean |
|---|---|---|---|
| L1: wrong class's noise level (5 derangements) | 98.16 | 80.38 | -18.22 |
| L2: all rows at class-5 level | 98.16 | 69.57 | -29.03 |

Corruption also applied to cols 65-265 (K1 only; C_ens is unaffected by those columns):

| family | C_ens U | K1 U, block untouched | K1 U, block corrupted too |
|---|---|---|---|
| noise | 92.06 | 95.80 | 82.75 |
| missing | 86.72 | 91.18 | 85.29 |
| impulse | 86.09 | 92.15 | 91.63 |

K1 LOFO mean with F3-F5 hitting the block too: 82.83 (C_ens 81.18)
