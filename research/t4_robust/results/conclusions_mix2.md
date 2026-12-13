# Addendum 9 result: MIX2 (C_ens + protected LightGBM) — ADOPTED as the recommended model (2026-12-12)

| metric | C_ens | MIX | MIX2 | SL2 |
|---|---|---|---|---|
| clean | 98.16 | 98.67 | 98.37 | 98.27 |
| sit / stand recall | 95.49 / 96.06 | 96.64 / 97.10 | 95.78 / 96.82 | 95.65 / 96.36 |
| F1 calibration | 88.74 | 84.72 | 88.21 | 87.53 |
| F2 geometry | 52.28 | 68.10 | 64.51 | 63.77 |
| F3 noise | 92.06 | 90.05 | 92.67 | 92.04 |
| F4 missing | 86.72 | 77.09 | 87.06 | 86.50 |
| F5 impulse | 86.09 | 96.32 | 94.90 | 94.94 |
| mean F1-F5 | 81.18 | 83.25 | 85.47 | 84.95 |
| F6 (not sealed for MIX-derived) | 95.20 | 94.83 | 95.65 | 95.27 |
| p5 | 14.31 | 49.39 | 48.70 | 50.25 |
| **F7 sealed 2 (opened once)** | **94.01** | 94.42 | **95.26** | 95.06 |
| F7 dropout / quantization / row gain | 92.20 / 92.18 / 97.65 | 93.34 / 93.35 / 96.57 | 93.97 / 94.00 / 97.82 | 93.79 / 93.75 / 97.63 |
| latency, idle, 1 thread (median) | 2.69 ms | | 8.79 ms (NaN rows 22.2) | |

Plain Pattern LightGBM (PLGm) on F7: 93.30.

Gate: MIX2 g1 pass (clean +0.21; McNemar b/c 20/33 p=0.098, 19/39 p=0.012, 24/37 p=0.12, never in C_ens's favour),
g2 pass, g3 pass (mean +4.29, worst family F1 -0.53), g5 pass (8.79 ms <= 10). SL2 fails g3 (F1 -1.21).
Selected: MIX2 (only passer). F7: 95.26 >= C_ens 94.01 - 0.3 -> **ADOPT**.

Sanity checks: MIX2's C_ens half reproduces stored C_ens predictions exactly; F7-phase refits reproduce every candidate's
clean accuracy; label-permutation MIX2 (A->B) = 17.3% (chance 16.7%) -> no leakage.

Why the gain is real but partly structural: the +4.3 comes from F2 (+12.2) and F5 (+8.8). LightGBM reads only cols 266-560
(frequency domain). Pure sign-flip geometry levels (F2 l0, l3) change those columns by ~0.01 sd vs 0.2-0.4 sd on cols 0-64,
because a spectrum is unchanged by flipping an axis; swaps (l1, l2, l4) do move them (0.28-0.35 sd). Trees are insensitive to
spike magnitude and the flag step turns spikes into imputed cells. Cost: ~3x slower per row than C_ens (8.8 vs 2.7 ms).
