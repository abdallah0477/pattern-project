# T2 findings: the injected class-dependent noise (which columns, what model) and drop vs denoise

Script: `research/t2_noise/t2_noise_analysis.py` (fixed seeds, paths relative to the script; last run 333.9 s on 16 cores).
Data: local `Device_A/train_data.csv` (3604 rows) and `Device_B/train_data.csv` (3605 rows) only.
Every number below is copied from that run's stdout. Outputs: `noisy_columns.csv` (per-column evidence), `t2_method_results.csv` (Goal 2 table), `figures/t2_noise_per_column.png`, `figures/t2_noise_model.png`.

## Summary

- **Noisy set = exactly columns 65-265 (201 columns, contiguous), the same on A and B.** The per-column ladder slope `s_j^2` (fit of within-class variance `var_k = v0_j + s_j^2 * sigma_k^2`) is 0.842-1.088 (A) / 0.862-1.127 (B) on cols 65-265 and at most 0.0203 in absolute value on all 360 other columns. The edges are sharp on both sides (col 64: -0.001, col 65: 0.967; col 265: 0.911, col 266: -0.002 on A). The crude "sd ratio class5/class0 > 3" check flags 224 (A) / 226 (B) columns. 23 / 25 of them are outside 65-265 and have ladder slope ≤ 0.0110, so they are natural activity differences, not noise.
- **Noise model:** an independent Gaussian draw per cell, zero-mean, **absolute** scale (the same for every column), with a fixed std per class:
  - sigma_k = 0.149, 1.102, 2.059, 3.011, 4.006, 4.986 (A) and 0.149, 1.098, 2.066, 2.989, 3.970, 4.945 (B) for walk/up/down/sit/stand/lay;
  - this is linear in the class id, sigma_k ≈ 0.134 + 0.967·k (A) and 0.142 + 0.958·k (B).
  - The noise is measured directly from the 13 exact duplicate pairs (cols 200-212 vs 213-225: tBodyAccMag == tGravityAccMag in the UCI-HAR layout), whose difference is pure noise.
- **SNR in the noisy block is tiny:**
  - natural variance / pooled noise variance has median 0.0092 (A) / 0.0095 (B) and max 0.0553 / 0.0547;
  - per class, the median SNR is about 4.1 for walking, 0.075 for upstairs and ≤ 0.022 for the other classes.
  - Apart from the leak, these 201 columns carry almost no usable signal.
- **Drop vs denoise.** Leak-free methods give 96.6-97.2% LODO, and only methods that read the per-row noise *magnitude* go higher. Keep-as-is RBF-SVM gives 98.78 / 98.92, but it collapses to 56.09 / 55.66 when every test row is brought to the class-5 noise level (L2).
- **Recommendation:**
  - **drop 65-265** (LR 96.89 / 96.59, SVM 96.64 / 96.98; L1 and L2 drops are 0.00 by construction);
  - or, as a small optional gain, **replace them by a ridge reconstruction from the clean columns (c1_regfill)**: LR 97.03 / 96.67, SVM 97.23 / 97.11, with L1 and L2 drops of 0.00, because the noisy cells are never read.
  - Do **not** rescale by the row's noise level (d) or use per-row Wiener weights (c3): both leak.

---

## Goal 1: which columns, and the noise model

### 1a. Noise read off the exact duplicate pairs (cols 200-212 vs 213-225)

`d = (x_i − x_j)/√2` removes the natural part exactly, so `d ~ N(0, sigma_k^2)` if the noise is independent per cell. Sanity check: the clean exact pair 16 vs 281 (energy, time vs frequency domain) has an sd of difference of only 0.0041 (A) / 0.0080 (B).

| | walk | up | down | sit | stand | lay |
|---|---|---|---|---|---|---|
| sigma_k, A | 0.149 | 1.102 | 2.059 | 3.011 | 4.006 | 4.986 |
| sigma_k, B | 0.149 | 1.098 | 2.066 | 2.989 | 3.970 | 4.945 |
| noise mean, A (SE) | 0.001 (0.002) | -0.008 (0.013) | -0.01 (0.025) | -0.048 (0.033) | 0.008 (0.042) | -0.061 (0.054) |
| noise mean, B (SE) | -0.001 (0.002) | -0.01 (0.013) | -0.004 (0.025) | 0.062 (0.033) | -0.006 (0.044) | -0.068 (0.052) |
| excess kurtosis, A | 0.022 | -0.055 | 0.051 | 0.006 | -0.046 | -0.054 |
| excess kurtosis, B | -0.004 | 0.032 | 0.122 | 0.001 | -0.014 | 0.015 |

- **Gaussian, not uniform.** The kurtosis is ≈ 0 in every class. A difference of two uniforms would give -0.6; uniform noise in a single cell would give -1.2. The single-cell check agrees: in class 5 the noisy-column residuals have median excess kurtosis -0.002 (A) / -0.042 (B), with 5-95% range [-0.273, 0.338] / [-0.298, 0.228]. Clean columns are heavy-tailed (median 32.79 / 56.58). Skewness is at most 0.041 in absolute value. See `figures/t2_noise_model.png`.
- **Linear ladder.** The fit is sigma_k = 0.134 + 0.967·k (A), with residuals at most 0.025 in absolute value, and 0.142 + 0.958·k (B). Class 0 (walking) is **not** noise-free: sigma_0 = 0.149.
- **sigma is fixed per class, not drawn per row.** Within a class, the sd of the per-row estimate sigma_hat (from the 13 pairs) matches the chi(13) sampling sd. The observed/expected ratio is 0.971-1.068 (A) and 0.970-1.044 (B).
- **Independent across cells.** Within class 3 / class 5, the mean |r| among the 13 difference columns is 0.031 / 0.026 (A) and 0.035 / 0.026 (B). Pure independence would give E|r| of about 0.030-0.032.
- **Same level in every column.** The CV of the per-pair sigma across the 13 pairs is 0.021-0.029 (A) and 0.018-0.030 (B). That equals the pure sampling CV (0.027-0.031).
- **Not tied to row order.** corr(sigma_hat, row index) = 0.007 (A) / 0.000 (B). corr(sigma_hat, label) = 0.938 / 0.937.
- **Same on A and B.** The sigma_k values agree to ≤ 0.041 (class 5).

### 1b. Per-column evidence (`noisy_columns.csv`, `figures/t2_noise_per_column.png`)

| evidence | Device A | Device B |
|---|---|---|
| columns with ladder slope > 0.5 on both devices | 201: min 65, max 265, contiguous | same |
| slope on noisy cols, median [min, max] | 0.964 [0.842, 1.088] | 0.980 [0.862, 1.127] |
| slope on clean cols, max abs (median abs) | 0.0203 (0.0015) | 0.0203 (0.0016) |
| ladder-fit R² on noisy cols, min / median | 0.9792 / 0.9977 | 0.9790 / 0.9978 |
| ladder-fit R² on clean cols, median | 0.445 | 0.426 |
| class-5 max \|r\| with any column: noisy median (max) / clean median | 0.123 (0.185) / 0.982 | 0.115 (0.181) / 0.983 |
| class-0 max \|r\| (low noise): noisy / clean median | 0.600 / 0.963 | 0.617 / 0.963 |
| "sd5/sd0 > 3" crude flag (outside 65-265) | 224 (23) | 226 (25) |

- **Correlations.** At the class-5 noise level, a noisy column correlates with nothing; its max |r| is about the size of the sampling null. Clean columns keep r ≈ 0.98 with their natural partners. Clean columns with a low max |r| in class 5 are only 554-557 (angle features); their slope is ~0, so they are not noisy.
- **Slope differences between columns are sampling noise.** The A-vs-B correlation of the per-column slopes on noisy columns is r = 0.032. If each column had its own noise scale, the slopes would agree across devices.

### 1c. Absolute, not relative to column scale

- The excess variance (class 5 − class 0) on noisy columns has mean 23.889 (A) / 24.049 (B). The expected value, sigma_5² − sigma_0², is 24.837 / 24.427.
- Its CV across columns is 0.055 / 0.055. The pure sampling CV is 0.055 / 0.053, so the noise variance is the same in every column.
- That variance does not track the column's natural sd: corr = -0.028 (A) / -0.057 (B), while the natural sd ranges from 0.045 to 0.589 (A) and 0.020 to 0.602 (B). **The noise is absolute, not a fraction of each column's scale.**

### 1d. Zero-mean? (class means)

- The duplicate-pair differences are zero-mean within SE (table 1a). But a difference cancels any mean that is common to both cells.
- Independent check, against clean exact partners. For each noisy column, take the best affine clean partner fitted on class 0, and keep it only if its class-0 residual sd is at most 1.05·sigma_0: 36 columns (A) / 37 (B). The mean residual per class is:
  - A: [-0.000, -0.014, 0.017, -0.139, -0.156, -0.135], SE [0.001, 0.008, 0.015, 0.02, 0.025, 0.033];
  - B: [-0.000, -0.004, -0.004, -0.115, -0.091, -0.106].
  - Per-class medians over columns are smaller: A [0, -0.016, -0.001, -0.048, -0.042, -0.109]; B [0, 0, 0.01, -0.058, -0.025, -0.083].
- Interpretation [inference]: the small negative values only appear in the static classes, and their medians are smaller still. That fits partner relations fitted on walking that do not hold exactly for static postures. A noise mean, if any, is at most about 0.15, which is ≤ 3% of sigma_k. **Treat the noise as zero-mean: class means are not shifted, only variances.**

### 1e. Signal-to-noise per column

- Natural variance is approximated as between-class variance of the class means plus the class-0 within-class variance minus sigma_0². The simpler "total var − pooled noise var" is unusable: its sampling error is larger than the natural variance.
- Natural variance of the noisy columns: median 0.0912 (A) / 0.0934 (B), 5-95% range [0.034, 0.314] / [0.034, 0.327]. Clean columns: median 0.0626 / 0.0636.
- Pooled noise variance: 9.950 (A) / 9.778 (B).
- SNR = natural / pooled noise: median 0.0092 / 0.0095, max 0.0553 / 0.0547.
- Per-class median SNR (natural var / sigma_k²): A [4.094, 0.075, 0.021, 0.01, 0.006, 0.004]; B [4.191, 0.077, 0.022, 0.011, 0.006, 0.004].
- **Implication:** only the walking rows keep useful natural information in 65-265. For every other class the noise is 13-250× the natural variance. No per-row denoiser can recover much, and the information is largely redundant with clean columns anyway (see c1).

### Layout note [partly verified]

- The column names come from the UCI-HAR `features.txt` order, which I know from memory; the file is not in the repo. Under that order, 65-265 runs from tGravityAcc-arCoeff-X,1 to fBodyAcc-mean-X, covering tBodyAccJerk, tBodyGyro, tBodyGyroJerk and all five *Mag* families.
- Verified pieces: the 200-212 == 213-225 duplication (r stays high in class 0, and the difference is pure noise) and the 16 ≡ 281 energy duplicate (difference sd 0.0041). The rest of the naming is not verified.

---

## Goal 2: drop vs denoise

### Methods

Offset fix for all methods: per row, subtract the median of cols 15-64 from the whole block 15-135. This uses no constants and no noisy cells. Every transform is per-row with constants fitted on the training device. sigma_hat = the row's own label-free noise estimate from the 13 duplicate pairs.

| id | method |
|---|---|
| a_drop | clean columns only (360) |
| b_keep | all 561 (leaky reference) |
| c1_regfill | clean + ridge(α=10) prediction of the 201 noisy columns from the clean columns. The noisy cells are never read at test time. |
| c2_wiener_const | clean + P + w_j(x − P), with w_j = r_j/(r_j + pooled noise var). r_j is the out-of-fold residual natural variance. The weights are constant (do not depend on the row). |
| c3_wiener_row | as c2, but with per-row weights r_j/(r_j + sigma_hat_i²) |
| c4_pca_lowrank | clean + scores on the PCA components of the noisy block whose eigenvalue exceeds a pure-noise null (simulated with the training rows' sigma_hat). Eigenvalues: [23.74, 16.85, 16.26, 16.22, 16.0] vs null 18.43 (A); [23.73, 16.95, 16.54, 16.28, 16.16] vs 17.88 (B). **Only 1 component survives.** |
| d_rescale | clean + (x − train median)/sigma_hat_i (the row's noisy block divided by its own noise std) |
| e_aggregates | clean + 13 duplicate-pair averages + 10 sign-aligned family means of z-scored noisy columns (UCI families) |
| f_equalize_train | training rows get extra noise up to the 99th percentile of sigma_hat (label-free); test rows are used as-is |
| f_equalize_both | the same up-noising also applied to each test row (stochastic, seeded) |
| g_sigma_only | log sigma_hat alone (leak-magnitude reference) |

**Models:** StandardScaler + LR (C=1), and StandardScaler + RBF-SVM (C=10, gamma='scale').

**Leak tests on the held-out device.** Test labels are used only to decide how much noise to add.
- **L1:** 5 random derangements π of the classes. Each test row gets extra N(0, sigma_π(y)² − sigma_y²) noise on 65-265 **when that is positive**. Noise cannot be removed, so the test only moves rows upward; on average 45.6% of rows are changed.
- **L2:** every row is brought up to the class-5 level (80.5% of rows changed).
- **chg / chg0:** accuracy on just the changed rows, after / before the extra noise.

### Results (accuracy %, `t2_method_results.csv`)

| method | model | dir | clean | L1 | dL1 | L1chg | chg0 | L2 | dL2 | L2chg | chg0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_drop | LR | A→B | 96.89 | 96.89 | 0.00 | 96.75 | 96.75 | 96.89 | 0.00 | 96.18 | 96.18 |
| a_drop | LR | B→A | 96.59 | 96.59 | 0.00 | 96.50 | 96.50 | 96.59 | 0.00 | 95.83 | 95.83 |
| a_drop | SVM | A→B | 96.64 | 96.64 | 0.00 | 96.46 | 96.46 | 96.64 | 0.00 | 96.00 | 96.00 |
| a_drop | SVM | B→A | 96.98 | 96.98 | 0.00 | 97.12 | 97.12 | 96.98 | 0.00 | 96.37 | 96.37 |
| b_keep | LR | A→B | 94.34 | 93.40 | -0.94 | 92.75 | 94.82 | 91.26 | -3.08 | 89.35 | 93.18 |
| b_keep | LR | B→A | 93.01 | 91.91 | -1.09 | 91.06 | 93.50 | 90.21 | -2.80 | 88.21 | 91.63 |
| b_keep | SVM | A→B | 98.78 | 85.41 | -13.36 | 66.91 | 98.35 | 56.09 | -42.69 | 45.45 | 98.48 |
| b_keep | SVM | B→A | 98.92 | 84.79 | -14.13 | 65.66 | 98.84 | 55.66 | -43.26 | 45.85 | 98.68 |
| **c1_regfill** | LR | A→B | **97.03** | 97.03 | 0.00 | 97.05 | 97.05 | 97.03 | 0.00 | 96.38 | 96.38 |
| **c1_regfill** | LR | B→A | **96.67** | 96.67 | 0.00 | 96.56 | 96.56 | 96.67 | 0.00 | 95.97 | 95.97 |
| **c1_regfill** | SVM | A→B | **97.23** | 97.23 | 0.00 | 96.97 | 96.97 | 97.23 | 0.00 | 96.83 | 96.83 |
| **c1_regfill** | SVM | B→A | **97.11** | 97.11 | 0.00 | 97.17 | 97.17 | 97.11 | 0.00 | 96.68 | 96.68 |
| c2_wiener_const | LR | A→B | 97.06 | 96.92 | -0.14 | 96.83 | 97.12 | 96.45 | -0.61 | 95.66 | 96.42 |
| c2_wiener_const | LR | B→A | 95.92 | 95.73 | -0.19 | 95.53 | 96.01 | 95.12 | -0.80 | 94.07 | 95.05 |
| c2_wiener_const | SVM | A→B | 97.23 | 97.18 | -0.04 | 96.94 | 97.06 | 97.14 | -0.08 | 96.69 | 96.80 |
| c2_wiener_const | SVM | B→A | 96.98 | 97.00 | 0.03 | 97.06 | 97.02 | 96.75 | -0.22 | 96.20 | 96.48 |
| c3_wiener_row | LR | A→B | 96.59 | 96.61 | 0.02 | 96.74 | 96.69 | 96.98 | 0.39 | 96.38 | 95.90 |
| c3_wiener_row | LR | B→A | 95.87 | 95.89 | 0.03 | 95.95 | 95.91 | 96.00 | 0.14 | 95.15 | 94.98 |
| c3_wiener_row | SVM | A→B | 97.23 | 96.74 | -0.49 | 96.06 | 97.17 | 96.75 | -0.47 | 96.24 | 96.83 |
| c3_wiener_row | SVM | B→A | 97.17 | 96.50 | -0.67 | 95.92 | 97.46 | 96.39 | -0.78 | 95.80 | 96.75 |
| c4_pca_lowrank | LR | A→B | 96.92 | 96.94 | 0.02 | 96.81 | 96.77 | 96.84 | -0.08 | 96.11 | 96.21 |
| c4_pca_lowrank | LR | B→A | 96.61 | 96.59 | -0.03 | 96.45 | 96.50 | 96.56 | -0.06 | 95.80 | 95.87 |
| c4_pca_lowrank | SVM | A→B | 96.59 | 96.57 | -0.02 | 96.37 | 96.42 | 96.62 | 0.03 | 95.97 | 95.93 |
| c4_pca_lowrank | SVM | B→A | 96.98 | 97.00 | 0.03 | 97.15 | 97.10 | 97.03 | 0.06 | 96.44 | 96.37 |
| d_rescale | LR | A→B | 94.98 | 90.80 | -4.18 | 85.73 | 95.15 | 90.18 | -4.80 | 87.84 | 93.80 |
| d_rescale | LR | B→A | 94.31 | 90.59 | -3.72 | 86.00 | 94.46 | 89.54 | -4.77 | 87.26 | 93.09 |
| d_rescale | SVM | A→B | 95.12 | 88.64 | -6.48 | 80.96 | 95.61 | 88.40 | -6.71 | 85.80 | 94.14 |
| d_rescale | SVM | B→A | 95.01 | 89.68 | -5.32 | 83.35 | 95.42 | 88.79 | -6.22 | 86.34 | 93.93 |
| e_aggregates | LR | A→B | 96.50 | 96.31 | -0.20 | 96.08 | 96.48 | 95.73 | -0.78 | 94.73 | 95.69 |
| e_aggregates | LR | B→A | 96.56 | 96.41 | -0.15 | 96.19 | 96.50 | 96.28 | -0.28 | 95.46 | 95.80 |
| e_aggregates | SVM | A→B | 96.78 | 96.08 | -0.70 | 94.84 | 96.66 | 95.15 | -1.64 | 94.14 | 96.18 |
| e_aggregates | SVM | B→A | 97.06 | 96.29 | -0.77 | 95.09 | 97.11 | 95.39 | -1.66 | 94.44 | 96.48 |
| f_equalize_train | LR | A→B | 95.76 | 95.47 | -0.29 | 95.08 | 95.70 | 94.81 | -0.94 | 93.66 | 94.83 |
| f_equalize_train | LR | B→A | 95.31 | 95.01 | -0.31 | 94.60 | 95.33 | 94.15 | -1.17 | 92.92 | 94.34 |
| f_equalize_train | SVM | A→B | 94.87 | 94.71 | -0.16 | 94.60 | 94.89 | 94.67 | -0.19 | 93.49 | 93.73 |
| f_equalize_train | SVM | B→A | 95.39 | 95.34 | -0.06 | 95.56 | 95.68 | 95.14 | -0.25 | 94.07 | 94.37 |
| f_equalize_both | LR | A→B | 94.15 | 94.13 | -0.02 | 94.24 | 94.23 | 94.09 | -0.06 | 92.73 | 92.80 |
| f_equalize_both | LR | B→A | 93.42 | 93.41 | -0.01 | 93.20 | 93.29 | 93.23 | -0.19 | 91.77 | 92.00 |
| f_equalize_both | SVM | A→B | 94.59 | 94.56 | -0.03 | 94.29 | 94.37 | 94.51 | -0.08 | 93.35 | 93.45 |
| f_equalize_both | SVM | B→A | 94.45 | 94.57 | 0.12 | 94.83 | 94.58 | 94.98 | 0.53 | 93.87 | 93.22 |
| g_sigma_only | LR | A→B | 73.43 | 38.02 | -35.40 | 5.01 | 82.63 | 18.83 | -54.59 | 6.06 | 73.88 |
| g_sigma_only | LR | B→A | 71.89 | 36.96 | -34.93 | 3.76 | 80.55 | 18.31 | -53.58 | 4.51 | 69.94 |
| g_sigma_only | SVM | A→B | 73.73 | 38.40 | -35.33 | 7.07 | 84.67 | 18.39 | -55.34 | 8.55 | 77.29 |
| g_sigma_only | SVM | B→A | 74.45 | 39.16 | -35.29 | 5.97 | 83.62 | 19.17 | -55.27 | 7.86 | 75.36 |

### Reading the table

1. **Leak magnitude (b_keep SVM).** The RBF-SVM's 98.78 / 98.92 is the leak. On the rows given a wrong class's noise level, accuracy falls from 98.35 to 66.91 (L1). Under L2 it drops to 56.09 / 55.66 overall and 45.45 / 45.85 on the changed rows. LR cannot read variance linearly, so for LR the noisy columns only hurt: 94.34 / 93.01 vs 96.89 / 96.59 when dropped.
2. **The leak test is valid.** g_sigma_only collapses (L2: 18.83 / 18.31), so L1/L2 do detect a noise-magnitude reader. Its clean 73.4% is below the 98% quoted for the row std over cols 136-265: sigma_hat here uses only 13 duplicate pairs (13 dof), not 130 columns.
3. **Leak-free by construction (dL = 0.00):** a_drop and c1_regfill, which never read a noisy cell. c4_pca_lowrank is near-leak-free (|dL| ≤ 0.08) but adds nothing: 96.92 / 96.61 LR, essentially the same as drop.
4. **Mild leaks:**
   - c2_wiener_const: L2 -0.61 / -0.80 (LR). Its gain over c1 is nil.
   - e_aggregates: L2 -0.78 / -0.28 (LR), -1.64 / -1.66 (SVM). The duplicate-pair averages and family means still carry the noise magnitude.
   - f_equalize_train: L2 -0.94 / -1.17 (LR), and it lowers clean accuracy to 95.76 / 95.31.
5. **Clear leak:** d_rescale (dividing by the row's own sigma_hat). L1 -4.18 / -3.72 (LR) and -6.48 / -5.32 (SVM); on changed rows, 95.15 → 85.73. The natural part divided by sigma_hat carries 1/sigma, which is the class.
6. **c3_wiener_row** (per-row weights): SVM L1 -0.49 / -0.67, L2 -0.47 / -0.78. Per-row shrinkage weights depend on sigma_hat, so they encode the class.
7. **f_equalize_both** is leak-free (|dL| ≤ 0.53) but costs about 3 points (94.15 / 93.42 LR). It also makes test predictions random.
8. **Best leak-free method: c1_regfill.**
   - LR 97.03 / 96.67, vs drop 96.89 / 96.59: +0.14 / +0.08.
   - SVM 97.23 / 97.11, vs drop 96.64 / 96.98: +0.59 / +0.13.
   - For LR, c1 is still a linear function of the clean columns, so its +0.1 can only come from changed effective regularization [inference]. The SVM gain is larger, but no significance test was run, so treat both gains as within noise until T3 checks them with McNemar / more seeds.

### Per-sample inference cost

Setup: A-train, one B row at a time; includes the offset fix, the features and `predict` (sklearn, not folded); 300 rows after warm-up; single process.

| method | LR median / p95 (µs) | SVM median / p95 (µs) |
|---|---|---|
| a_drop | 461 / 510 | 1810 / 5044 |
| b_keep | 463 / 498 | 3379 / 4180 |
| c1_regfill | 968 / 1225 | 3809 / 10473 |
| c2_wiener_const | 1007 / 4580 | 3661 / 4048 |
| c3_wiener_row | 933 / 1436 | 3593 / 6871 |
| c4_pca_lowrank | 512 / 584 | 2022 / 2566 |
| d_rescale | 570 / 645 | 3788 / 4158 |
| e_aggregates | 682 / 749 | 2420 / 3645 |
| f_equalize_train | 452 / 485 | 3753 / 6815 |
| f_equalize_both | 681 / 755 | 4515 / 6210 |
| g_sigma_only | 491 / 567 | 799 / 1158 |

- c1 roughly doubles the LR cost because of the extra ridge-pipeline call.
- For LR, c1 can be folded algebraically into one affine map on the clean columns [inference, not implemented]: ridge prediction, scaler and LR are all affine. Folded, it costs the same as drop.

### Decision implications

- **Default: drop 65-265** (or c1_regfill if T3 confirms its +0.1-0.6). Both are leak-free by construction, and both are equally safe whether or not the hidden test set keeps "noise ∝ class".
- The offset fix should use the median of **15-64 only**, applied to the whole of 15-135. Cols 65-135 are noise-dominated, so a median over 15-135 would be contaminated.
- **Never** use per-row noise-scale features: row std of the noisy block, sigma_hat, division by sigma_hat, or per-row Wiener weights. Row-wise std normalization over a block that includes 65-135 leaks the same way. This supports the T1 suspicion that the +3 points of "median/std over 15-135" came from the leak.
- The noisy block cannot be usefully denoised: SNR is ≤ 0.022 for 4 of 6 classes and only 1 PCA component is above the noise null. The keep-as-is SVM's 98.8-98.9 is not reachable without the leak.
- T3 stress test: add L1/L2 (this file's definitions) as the "leak-break" control for any candidate that reads cols 65-265.
- **Reproducibility note:** a_drop LR A→B was 96.95 in an earlier run of this script (as in T1) and 96.89 in the final run. The only change was a 2-thread BLAS limit, so LR's lbfgs solution is sensitive to the thread count at the 0.06-point level. Differences of ≤ 0.1 point between methods are not meaningful.
