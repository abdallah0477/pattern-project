# Window-width comparison (P3e pipeline)

Clean = cross-device accuracy (%), average of A→B and B→A. Stress = mean / worst over 6 scenarios × 20 seeds × 2 directions.
McNemar p = exact two-sided test vs width 20 on clean predictions (both directions pooled).

## P3e P1d + aug + HGB

| width | windows | clean A→B | clean B→A | clean avg | stress mean | stress worst | McNemar vs 20 (b/c, p) | recall walk | recall up | recall down | recall sit | recall stand | recall lay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 36 | 97.48 | 97.95 | 97.71 | 97.06 | 61.88 | 48/66, p=0.111 | 98.7 | 98.6 | 97.6 | 95.2 | 96.0 | 100.0 |
| 20 | 19 | 97.84 | 98.09 | 97.96 | 97.23 | 68.73 | — | 99.1 | 98.5 | 98.2 | 95.6 | 96.3 | 100.0 |
| 30 | 13 | 97.67 | 98.39 | 98.03 | 96.97 | 49.28 | 57/52, p=0.702 | 99.3 | 98.3 | 98.2 | 95.7 | 96.6 | 100.0 |
| 40 | 10 | 97.98 | 98.14 | 98.06 | 96.73 | 18.78 | 57/50, p=0.562 | 99.3 | 98.3 | 98.6 | 96.1 | 96.1 | 100.0 |

## P3e P1d + aug + LR C=0.1

| width | windows | clean A→B | clean B→A | clean avg | stress mean | stress worst | McNemar vs 20 (b/c, p) | recall walk | recall up | recall down | recall sit | recall stand | recall lay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 36 | 96.89 | 96.53 | 96.71 | 95.67 | 70.67 | 61/85, p=0.057 | 98.2 | 97.7 | 98.1 | 93.2 | 93.6 | 99.8 |
| 20 | 19 | 97.25 | 96.84 | 97.05 | 95.15 | 61.40 | — | 98.2 | 97.8 | 98.5 | 94.3 | 93.8 | 99.9 |
| 30 | 13 | 96.75 | 96.53 | 96.64 | 94.83 | 51.11 | 50/79, p=0.013 | 98.8 | 96.9 | 98.1 | 93.5 | 92.9 | 99.9 |
| 40 | 10 | 96.59 | 96.48 | 96.53 | 94.62 | 52.75 | 44/81, p=0.001 | 98.3 | 97.2 | 98.2 | 92.8 | 93.1 | 99.8 |

## P1d std win (med/std) + HGB

| width | windows | clean A→B | clean B→A | clean avg | stress mean | stress worst | McNemar vs 20 (b/c, p) | recall walk | recall up | recall down | recall sit | recall stand | recall lay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 36 | 97.61 | 97.72 | 97.67 | 96.77 | 65.09 | 48/72, p=0.035 | 99.0 | 98.5 | 97.9 | 94.4 | 96.3 | 100.0 |
| 20 | 19 | 98.00 | 98.00 | 98.00 | 96.69 | 72.70 | — | 98.8 | 98.9 | 98.9 | 95.8 | 95.9 | 99.9 |
| 30 | 13 | 97.73 | 98.09 | 97.91 | 94.35 | 18.17 | 57/64, p=0.586 | 98.6 | 98.8 | 98.1 | 96.1 | 96.0 | 99.9 |
| 40 | 10 | 97.89 | 97.95 | 97.92 | 94.93 | 18.12 | 58/64, p=0.651 | 99.0 | 98.3 | 98.5 | 95.8 | 96.1 | 99.9 |

## P1d std win (med/std) + LR C=0.1

| width | windows | clean A→B | clean B→A | clean avg | stress mean | stress worst | McNemar vs 20 (b/c, p) | recall walk | recall up | recall down | recall sit | recall stand | recall lay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 36 | 97.36 | 97.14 | 97.25 | 95.32 | 63.79 | 59/64, p=0.719 | 98.2 | 98.0 | 98.5 | 94.3 | 94.9 | 99.9 |
| 20 | 19 | 97.45 | 97.20 | 97.32 | 93.86 | 59.16 | — | 98.4 | 98.2 | 98.3 | 94.8 | 94.6 | 99.9 |
| 30 | 13 | 97.09 | 97.14 | 97.11 | 92.60 | 53.63 | 64/79, p=0.242 | 98.7 | 97.3 | 98.1 | 94.8 | 94.1 | 99.8 |
| 40 | 10 | 97.03 | 96.61 | 96.82 | 91.28 | 50.47 | 61/97, p=0.005 | 98.4 | 97.4 | 98.1 | 94.0 | 93.4 | 99.9 |
