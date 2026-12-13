# C_ens weak spots (review, 2026-12-13)

Source: stored T4 confirmation units (`units/confirm/C_ens__{ens,svm,xgb}__*`), 3 aug seeds x 2 directions,
6 corruption seeds per level. Sub-kind = effective corruption seed mod 3 (B->A seeds carry +500). Recall per class is
walk, up, down, sit, stand, lay. Script: scratchpad weak2.py (re-derivable from the units).

C_ens = equal-weight soft vote of RBF-SVM (gamma 2^-8, softmax of OvR scores) + XGBoost (500 rounds), on the
360 kept columns (0-64, 266-560) after per-row window standardisation, trained on the training device + 3 mix0.5
copies + 1 calibration copy (E2), test-time flag (0.25) -> NaN -> KNN impute from 4,000 original training rows (E3).

## Ranked weak spots

| rank | where | C_ens | worst classes | MIX2 (has spectral-only LightGBM) |
|---|---|---|---|---|
| 1 | F2 geometry, axis swaps (levels 1, 2, 4: swap2, flip1+swap2, signed perm) | 26-40 % | all; stand 10-27 | 53-58 % |
| 2 | F5 saturation (clip to the training 1-99 % band shrunk by 2-40 %) | 78 -> 63 % | lay 61 -> 1, stand 31 -> 26 (sit 99-100: everything static becomes sit) | 97 -> 80 % |
| 3 | F4 missing, whole family x type groups, levels 3-4 | 79 -> 67 % | sit 54 -> 48, stand 57 | similar |
| 4 | F1 calibration, levels 3-4 | 85 -> 80 % | sit 65-80, stand 56-76, walk 66-91 | similar |
| 5 | F2 single flips (levels 0, 3) | 88 / 78 % | stand 70 / 34-50, sit 52-83 | 84 / 70 % |
| 6 | clean sit / stand | 95.5 / 96.1 | | |

Spikes alone are handled (98 % at 0.5 % cells, 90 % at 10 %): the flag -> KNN step works for isolated outliers.
Stuck columns are fine until level 4 (75 %).

## Per-member saturation (F5 kind 2)

| level | ens | SVM | XGB | R0 ens (no E2/E3) | MIX2 |
|---|---|---|---|---|---|
| 0 | 78.4 | 73.6 | 79.5 | 81.5 | 96.7 |
| 2 | 70.0 | 64.7 | 71.3 | 70.4 | 96.1 |
| 4 | 63.1 | 61.6 | 63.3 | 60.6 | 80.2 |

Both members fail the same way; E2/E3 do not help. Mechanism (hypothesis): lay / stand sit at the extremes of the
gravity-orientation time-domain columns (0-64, angle 554-560); clipping into the pooled-class training band moves them
onto sit. LightGBM reading only cols 266-560 (spectra) survives.

## Common cause and the link to dropping 65-265

- The failures concentrate on signed, absolute-level time-domain columns 0-64 (tBodyAcc, tGravityAcc mean/std/max/min/
  energy/iqr...) and the angle columns. After dropping 65-265 these are the ONLY time-domain columns left.
- Dropped with the block: every time-domain gyroscope and jerk feature, and the five time-domain MAGNITUDE signals
  (tBodyAccMag, tGravityAccMag, tBodyAccJerkMag, tBodyGyroMag, tBodyGyroJerkMag). Magnitudes are rotation- and
  axis-permutation-invariant, so the kept set has little geometry-invariant time-domain information and no redundant
  view of gravity: a corruption that hits cols 0-64 or the angles has no backup.
- Spectral columns (266-560) carry per-axis magnitudes (sign-invariant) and the f*Mag blocks (rotation-invariant).
