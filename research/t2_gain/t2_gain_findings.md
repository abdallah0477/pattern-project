# T2: preprocessing robust to unknown gains and offsets, leak-free

- **Script:** `research/t2_gain/t2_gain_analysis.py`. It uses fixed seeds and paths relative to the script. The last full run took **330 s** on 16 cores.
- **Full stdout:** `research/t2_gain/t2_gain_output.log`. Every number below is copied from that log.
- **Data:** local `Device_A/train_data.csv` (3604 rows) and `Device_B/train_data.csv` (3605 rows) only.
- **Leak-free:** the noisy columns are dropped in every pipeline (`--noisy`, default `65-265` inclusive; 201 columns dropped, 360 kept). Each test row is transformed alone, using its own values plus training constants.

## Top summary

- **Grouping used: G_win.** These are 19 contiguous windows of 20 kept columns (sizes 10-20), split at the observed offset-block boundary: 15-64 versus the rest. The type-aware grouping G_ft (UCI family × gain type) is better founded physically, but G_win wins both on clean accuracy and under shifts on contiguous blocks.
- **The UCI layout hypothesis checks out on our data.** It is the basis for G_ft and for the realistic stress test S1.
  - Columns tagged linear (L) or energy (E) all have their minimum at −1, and their static-class median is −0.987 / −1.000.
  - The log(x+1) slope against the family's log-std is +0.90 for L, +1.79 for E and +0.20 for invariant (I) columns (expected values 1, 2 and 0).
  - The correlation clusters in `feature_blocks.csv` are not usable as gain groups. One cluster holds 224 columns, and the size-weighted family purity is 0.354.
- **Best pipeline: P3e** = per-row median/std standardization in each G_win window, plus training augmentation with random per-group and per-block gains and offsets, then StandardScaler, then clip at ±10.
  - **With HGB:** clean LODO **97.84 (A→B) / 98.09 (B→A)**, average 97.96. Stress mean over the 6 scenarios **97.23**. Worst single cell **68.73** (S3_grp, B→A, one seed). Every other scenario's worst case is ≥ 92.92.
  - **With LR (C=0.1):** clean 97.25 / 96.84 (average 97.05), stress mean 95.15, worst 61.40. Numpy latency is **405 µs per sample**, against **7987 µs** for HGB through sklearn.
- **Cost of robustness: none on clean accuracy for LR, and −0.44 points for HGB.**
  - LR: the baseline P0 (center 15-64 + LR C=1) gets clean 96.75, stress mean 77.51, worst 15.53. P3e + LR C=0.1 gets clean 97.05, a gain of 0.30.
  - HGB: P0c + HGB gets clean 98.40 but stress mean 93.78 and worst 23.97. P3e + HGB gets 97.96 / 97.23 / 68.73.
- **Realistic gains are harmless for every pipeline.** Under S1 (per-family gain 0.90-1.10, propagated through min-max scaling, squared for energy), even P0 + LR keeps a mean/worst of 96.35/95.59. Robustness only matters for synthetic, large block shifts like the injected A-B offset. In the data, the injected shifts look synthetic, so that is the threat model that matters.

## 1. Feature groups

### 1.1 Evidence from the data (section [1] of the log)

The hypothesis is the public UCI-HAR 561 layout: 17 signal families plus 7 angle features. Each column gets a gain type:
- **L** (× g): std, mad, sma, iqr, magnitude statistics, FFT magnitude statistics.
- **E** (× g²): energy, bandsEnergy.
- **S** (signed, × g): mean, max and min of tri-axial time signals.
- **I** (invariant): arCoeff, correlation, entropy, maxInds, meanFreq, skewness/kurtosis, angle.

The checks use only clean columns (no offset, no injected noise; A and B pooled):

| type | n | col-min within 0.02 of −1 | median static-class median | slope of log(x+1) vs family log-std (median [IQR]) |
|---|---|---|---|---|
| L | 90 | 1.00 | −0.987 | +0.90 [+0.81, +1.05] |
| E | 139 | 1.00 | −1.000 | +1.79 [+1.53, +2.13] |
| S | 9 | 0.56 | −0.017 | −0.01 [−0.65, +0.44] |
| I | 72 (65 with slope) | 0.92 | −0.595 | +0.20 [−0.02, +0.35] |

- Slope of log(energyX+1) against log(stdX+1) on dynamic rows: fBodyAcc 1.90, fBodyGyro 1.84.
- **Interpretation:** the stored values are min-max scaled to [−1, 1], with raw 0 at −1 for magnitude-type features. So x+1 is proportional to the raw value, and a raw gain g acts as x → g(x+1) − 1 on L columns and as g² on E columns. Both have the form a·x + b·1 with a single (a, b) per group of one type. Per-row standardization (median/std) inside such a group therefore cancels the gain exactly.
- **Correlation clusters** (`feature_blocks.csv`, cut 0.5) on the clean columns: 46 clusters, 20 singletons, 16% of columns in clusters smaller than 3, largest cluster 224 columns, size-weighted family purity 0.354. These clusters do not recover gain groups, so I did not use them.

### 1.2 Groupings tested (section [2])

| grouping | definition | groups on the 360 kept cols | sizes (min/median/max) |
|---|---|---|---|
| G_ft | UCI family × type (L/E/S/I), split 15-64 / rest | 31 | 1/7/45 (4 groups < 3 cols) |
| G_fam | UCI family (all types), same split | 11 | 7/15/79 |
| G_win | contiguous windows of 20 kept columns, same split (layout-agnostic) | 19 | 10/20/20 |

How each group is handled:
- G_ft groups of type I outside 15-64 are left untouched (P1a/b) or standardized too (P1e).
- I-type groups inside 15-64, and groups with fewer than 3 columns, are only median-centred.
- Scale floor: 0.1 × the training median of the group's row scale.

## 2. Pipelines

All pipelines drop the noisy columns and end with StandardScaler (fitted on training data). "+clip" means clipping to ±10 after the scaler.

| id | per-row step |
|---|---|
| P0 | center 15-64 by row median (baseline) |
| P0c | P0 + clip |
| P1a / P1b | median/std (a) or median/IQR (b) standardization in G_ft groups |
| P1c | median/std in G_fam |
| P1d | median/std in G_win |
| P1e | P1a, but I-type groups are also standardized |
| P2 | log(x+1) then per-row centring in each L/E G_ft group (the CLR idea; gain becomes a shared offset); 15-64 as in P1a |
| P3a-f | P0c / P1a / P1c / P2 / P1d / P1e + augmentation |

- **Augmentation:** seed 12345 (A→B) / 12346 (B→A); 2 augmented copies plus the original. Each row gets 1-3 units. A unit is a random G_ft group (size ≥ 3) or a random contiguous block of 15-60 kept columns, each with probability 0.5. Each unit gets x → g·x + o, with g ~ logU[0.67, 1.5] and o ~ U(−2, 2) × the median column std of the unit.
- **P4 (ratio features)** is not run separately. Log-differences within a group are exactly the P2 centring, so P2 covers it.
- **Models:** LR with C ∈ {1, 0.1} on every pipeline. RBF-SVM (C=10, gamma='scale') on 5 pipelines. HGB (max_iter 300, lr 0.1, random_state 0) on 3 pipelines.
- **C was not tuned on held-out data.** Both LR values are reported.

## 3. Stress tests (section [6])

Each stress test is applied to the held-out device. A seed is one fixed transform for all rows, drawn from `default_rng([7919, scenario, seed, direction])`, which is disjoint from the augmentation seeds. There are 20 seeds per scenario and direction. The gain range (0.5-2.0) and the offset range (±6 std) are wider than the augmentation's (0.67-1.5 and ±2 std).

| scenario | definition |
|---|---|
| S1_phys | every UCI family gets its own g ~ logU[0.90, 1.10]. L: g(x+1) − 1; E: g²(x+1) − 1; S: g·x; I: unchanged. On held-out A, the gain is applied before A's injected offset (the generator uses the A−B column-mean offset; the models never see it). |
| S2_grp | 1-3 random G_ft groups (size ≥ 3) get g·x, g ~ logU[0.5, 2.0] |
| S2_win | 1-3 random contiguous blocks of 10-120 kept columns get g·x, g ~ logU[0.5, 2.0] |
| S3_grp / S3_win | as S2, plus a shared offset U(−6, 6) × the block's median column std |
| S4_blk | all of 15-64 get g·x, g ~ logU[0.5, 2.0] |

**Caveats:**
- S2_grp and S3_grp use the same G_ft partition that P1a and the augmentation use, so they favour G_ft-based pipelines. S2_win, S3_win and S4 are layout-agnostic.
- SVM stress cells were scored on a fixed stratified 1000-row subsample of the held-out device, because SVM prediction is slow. SVM clean accuracy uses the full device.

### 3.1 Summary over both directions

Each cell is the mean over the two directions, then the worst over both directions and all seeds. All values are accuracy in %. Copied from [6b] and sorted by stress mean.

| pipeline | model | clean | S1_phys | S2_grp | S2_win | S3_grp | S3_win | S4_blk | stress mean | stress worst |
|---|---|---|---|---|---|---|---|---|---|---|
| P3e P1d + aug | HGB | 97.96 | 97.88/97.39 | 97.50/95.14 | 97.38/94.31 | 96.04/68.73 | 96.60/92.92 | 97.96/97.84 | 97.23 | 68.73 |
| P3b P1a + aug | HGB | 97.96 | 97.95/97.61 | 97.86/95.23 | 96.56/79.50 | 97.26/90.46 | 92.86/49.78 | 97.90/97.25 | 96.73 | 49.78 |
| P3e P1d + aug | SVM C=10 | 97.99 | 97.42/96.50 | 96.56/83.50 | 95.99/74.50 | 92.94/36.60 | 93.49/61.50 | 97.60/97.00 | 95.67 | 36.60 |
| P3e P1d + aug | LR C=0.1 | 97.05 | 97.01/96.67 | 95.88/74.94 | 94.97/71.45 | 93.63/68.09 | 92.36/61.40 | 97.05/96.84 | 95.15 | 61.40 |
| P3f P1e + aug | LR C=0.1 | 95.76 | 95.74/95.42 | 95.74/95.37 | 92.75/32.52 | 95.75/95.34 | 92.21/62.68 | 95.72/95.03 | 94.65 | 32.52 |
| P3e P1d + aug | LR C=1 | 96.82 | 96.78/96.39 | 95.38/70.45 | 94.16/64.98 | 92.98/65.82 | 91.03/60.49 | 96.82/96.64 | 94.53 | 60.49 |
| P3b P1a + aug | LR C=0.1 | 96.50 | 96.48/96.12 | 96.33/95.23 | 92.99/31.77 | 94.10/74.17 | 90.35/63.90 | 96.32/95.75 | 94.43 | 31.77 |
| P3f P1e + aug | LR C=1 | 95.64 | 95.61/95.17 | 95.62/95.28 | 92.28/40.90 | 95.64/95.23 | 91.35/60.35 | 95.50/94.70 | 94.33 | 40.90 |
| P3c P1c + aug | LR C=0.1 | 96.34 | 96.30/96.03 | 95.24/79.77 | 93.90/71.00 | 93.29/72.67 | 90.90/49.47 | 96.34/96.23 | 94.33 | 49.47 |
| P3b P1a + aug | LR C=1 | 96.28 | 96.29/95.98 | 96.06/93.98 | 92.47/41.23 | 93.88/71.79 | 89.78/63.32 | 96.20/95.34 | 94.11 | 41.23 |
| P1e std ft +I groups (med/std) | LR C=0.1 | 96.02 | 96.02/95.87 | 95.99/95.48 | 90.11/33.27 | 96.01/95.76 | 89.51/67.98 | 95.75/95.01 | 93.90 | 33.27 |
| P1d std win20 (med/std) | LR C=0.1 | 97.32 | 97.21/96.98 | 94.91/70.45 | 92.65/70.26 | 90.55/59.16 | 90.50/61.04 | 97.32/97.20 | 93.86 | 59.16 |
| P3b P1a + aug | SVM C=10 | 97.14 | 96.72/96.30 | 96.59/96.00 | 93.78/30.30 | 95.23/82.60 | 83.97/18.10 | 96.65/95.80 | 93.82 | 18.10 |
| P0c center15-64 +clip | HGB | 98.40 | 98.28/97.84 | 97.48/89.51 | 89.81/23.97 | 95.86/81.14 | 83.06/34.52 | 98.21/97.23 | 93.78 | 23.97 |
| P3c P1c + aug | LR C=1 | 96.44 | 96.35/96.06 | 95.06/76.89 | 93.55/69.03 | 92.88/69.89 | 88.30/41.43 | 96.44/96.39 | 93.76 | 41.43 |
| P3d P2 + aug | LR C=0.1 | 96.43 | 96.41/96.20 | 96.10/93.09 | 92.03/29.55 | 92.77/73.95 | 88.57/60.90 | 96.30/95.56 | 93.69 | 29.55 |
| P3d P2 + aug | LR C=1 | 96.56 | 96.48/96.14 | 96.06/93.29 | 90.92/22.45 | 92.88/73.90 | 87.77/62.15 | 96.40/95.64 | 93.42 | 22.45 |
| P1e std ft +I groups (med/std) | LR C=1 | 95.48 | 95.49/95.26 | 95.49/95.15 | 87.38/23.14 | 95.49/95.17 | 86.71/62.24 | 95.28/94.65 | 92.64 | 23.14 |
| P1d std win20 (med/std) | LR C=1 | 96.95 | 96.83/96.25 | 92.62/68.56 | 90.61/72.39 | 87.89/55.45 | 88.05/71.48 | 96.95/96.61 | 92.16 | 55.45 |
| P1a std ft (med/std) | LR C=0.1 | 96.45 | 96.43/96.03 | 96.31/95.39 | 89.86/31.80 | 90.67/57.35 | 81.99/57.55 | 96.30/95.73 | 91.93 | 31.80 |
| P1b std ft (med/IQR) | LR C=0.1 | 95.96 | 95.96/95.62 | 95.87/94.70 | 90.53/37.93 | 89.85/55.58 | 79.88/49.26 | 95.91/95.48 | 91.33 | 37.93 |
| P3a P0c + aug | LR C=0.1 | 96.38 | 96.26/95.95 | 93.76/34.27 | 88.56/23.56 | 90.71/73.92 | 81.92/38.82 | 95.39/92.87 | 91.10 | 23.56 |
| P3a P0c + aug | LR C=1 | 96.55 | 96.45/96.20 | 93.54/37.40 | 88.17/23.92 | 90.47/57.05 | 81.10/30.80 | 95.09/91.62 | 90.80 | 23.92 |
| P1a std ft (med/std) | LR C=1 | 96.41 | 96.40/95.95 | 96.20/94.95 | 87.79/22.36 | 88.40/34.13 | 78.65/40.72 | 96.18/95.56 | 90.60 | 22.36 |
| P1b std ft (med/IQR) | LR C=1 | 95.88 | 95.87/95.64 | 95.68/93.51 | 88.48/26.28 | 87.11/31.58 | 77.77/49.15 | 95.77/95.03 | 90.11 | 26.28 |
| P1a std ft (med/std) | SVM C=10 | 97.25 | 97.00/96.20 | 96.96/96.20 | 86.97/31.10 | 93.98/76.50 | 64.27/18.10 | 97.01/96.20 | 89.37 | 18.10 |
| P2  log-center ft | LR C=0.1 | 96.05 | 96.07/95.78 | 95.46/87.46 | 85.11/38.07 | 89.10/60.60 | 72.94/43.97 | 95.98/95.34 | 89.11 | 38.07 |
| P1c std fam (med/std) | LR C=0.1 | 96.50 | 96.28/95.92 | 92.42/58.66 | 88.61/69.29 | 87.86/54.83 | 71.11/24.47 | 96.50/96.39 | 88.80 | 24.47 |
| P2  log-center ft | LR C=1 | 95.96 | 96.00/95.73 | 95.17/85.69 | 80.03/22.78 | 86.06/39.28 | 70.24/41.89 | 95.98/95.31 | 87.25 | 22.78 |
| P1c std fam (med/std) | LR C=1 | 96.71 | 96.45/95.67 | 89.31/52.61 | 84.51/55.53 | 82.96/37.86 | 64.12/24.22 | 96.71/96.53 | 85.68 | 24.22 |
| P1d std win20 (med/std) | SVM C=10 | 98.07 | 97.62/96.70 | 91.38/37.50 | 78.42/36.70 | 74.36/14.20 | 69.91/14.50 | 97.80/97.40 | 84.92 | 14.20 |
| P0c center15-64 +clip | LR C=0.1 | 96.16 | 96.12/95.78 | 91.44/30.94 | 76.61/16.62 | 78.52/31.21 | 57.66/16.84 | 90.05/72.56 | 81.73 | 16.62 |
| P0  center15-64 | LR C=0.1 | 96.23 | 96.14/95.87 | 90.83/26.89 | 74.10/16.59 | 72.94/16.06 | 53.37/14.54 | 90.08/72.56 | 79.58 | 14.54 |
| P0c center15-64 +clip | LR C=1 | 96.80 | 96.37/95.67 | 88.00/31.49 | 72.20/16.59 | 74.53/32.62 | 55.98/17.04 | 89.92/67.57 | 79.50 | 16.59 |
| P0  center15-64 | LR C=1 | 96.75 | 96.35/95.59 | 86.57/31.44 | 70.45/16.59 | 69.09/15.53 | 52.65/16.59 | 89.94/68.16 | 77.51 | 15.53 |
| P0  center15-64 | SVM C=10 | 96.81 | 96.38/96.00 | 80.49/14.10 | 55.37/14.10 | 52.44/14.10 | 21.44/14.10 | 89.35/48.30 | 65.91 | 14.10 |

### 3.2 Per direction for the main candidates (from [6a])

| pipeline | model | dir | clean | S1 | S2_grp | S2_win | S3_grp | S3_win | S4 | mean | worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P3e P1d + aug | HGB | A->B | 97.84 | 97.71/97.39 | 97.36/96.12 | 97.32/95.62 | 97.19/94.09 | 96.55/94.84 | 97.84/97.84 | 97.33 | 94.09 |
| P3e P1d + aug | HGB | B->A | 98.09 | 98.05/97.86 | 97.65/95.14 | 97.45/94.31 | 94.88/68.73 | 96.66/92.92 | 98.09/98.09 | 97.13 | 68.73 |
| P3e P1d + aug | LR C=0.1 | A->B | 97.25 | 97.17/96.98 | 96.57/94.23 | 95.91/87.10 | 94.94/87.30 | 93.62/82.86 | 97.25/97.25 | 95.91 | 82.86 |
| P3e P1d + aug | LR C=0.1 | B->A | 96.84 | 96.86/96.67 | 95.18/74.94 | 94.02/71.45 | 92.33/68.09 | 91.11/61.40 | 96.84/96.84 | 94.39 | 61.40 |
| P0  center15-64 | LR C=1 | A->B | 96.95 | 96.51/95.76 | 90.53/59.28 | 76.34/44.41 | 72.58/15.53 | 55.42/25.08 | 87.73/68.16 | 79.85 | 15.53 |
| P0  center15-64 | LR C=1 | B->A | 96.56 | 96.19/95.59 | 82.61/31.44 | 64.57/16.59 | 65.60/16.59 | 49.89/16.59 | 92.14/73.34 | 75.17 | 16.59 |
| P0c center15-64 +clip | HGB | A->B | 98.20 | 98.16/97.84 | 97.73/95.31 | 92.98/73.40 | 96.11/81.14 | 85.06/65.94 | 97.96/97.45 | 94.67 | 65.94 |
| P0c center15-64 +clip | HGB | B->A | 98.61 | 98.41/98.20 | 97.23/89.51 | 86.64/23.97 | 95.61/83.16 | 81.06/34.52 | 98.46/97.23 | 92.90 | 23.97 |

### 3.3 Observations and what they imply

1. **Without per-row normalization, a synthetic gain is catastrophic.**
   - P0 + LR falls to a stress mean of 77.51 with worst cells of 14-17%, close to always predicting one class.
   - P0 + SVM is worse still (mean 65.91).
   - **Implication:** plain centring of 15-64 is not enough if the hidden device carries a block gain.
2. **The exact invariance holds where the theory says it should.**
   - On S4 (gain on all of 15-64), P1c, P1d and P3e keep the S4 worst case equal to clean (for example P1d + LR C=0.1: 97.32 clean, 97.20 worst).
   - P1a/P1b lose a little on S4 (P1a + LR C=0.1: 96.45 → 95.73 worst), because the I-type group inside 15-64 is only centred, not scaled.
3. **G_win beats G_ft on the layout-agnostic scenarios.**
   - S2_win worst: P1d 70.26 vs P1a 31.80 (LR C=0.1).
   - Clean: P1d 97.32 vs P1a 96.45, the best clean LR in the table.
   - **Inference, not tested:** contiguous windows match contiguous injected blocks (the A-B shift was the contiguous block 15-135, which ignores family boundaries), and windows mix types, so they keep more between-type information.
4. **Augmentation is necessary for the random-block scenarios, and it does not cost clean accuracy here.**
   - P1d → P3e (LR C=0.1): stress mean 93.86 → 95.15, clean 97.32 → 97.05.
   - With HGB, augmentation plus windows is the clear winner. HGB without normalization (P0c) has the best clean score (98.40) but the S2_win worst is 23.97.
5. **Losers:**
   - The log/CLR variant (P2): stress mean 89.11 at best without augmentation and 93.69 with it.
   - Family-level groups (P1c): too coarse.
   - Median/IQR (P1b) has lower clean accuracy and stress mean than median/std (P1a): 95.96 / 91.33 vs 96.45 / 91.93 at LR C=0.1. Its S2_win worst is higher, though (37.93 vs 31.80).
   - SVM is the most fragile model under large shifts, even with augmentation (P3e + SVM worst 36.60).
6. **The remaining weak spot is S3_grp on B→A for P3e + HGB:** one seed at 68.73, while the mean of that cell is 94.88. A large gain plus offset on a group that straddles windows is only partly cancelled. The LR version has the same pattern (worst cells all in B→A).

## 4. Inference time (section [7], one row at a time after warm-up, held-out device)

| pipeline + model | path | median µs | p95 µs | parity |
|---|---|---|---|---|
| P0c + LR C=0.1 | numpy (prep + affine) | 34 | 85 | 100.00% of 2000 rows |
| P3b (G_ft) + LR C=0.1 | numpy | 430 | 453 | 100.00% of 2000 |
| **P3e (G_win) + LR C=0.1** | numpy | **405** | 443 | 100.00% of 2000 |
| P3f + LR C=0.1 | numpy | 589 | 615 | 100.00% of 2000 |
| **P3e + HGB** | numpy prep + sklearn `predict` on 1 row | **7987** | 8067 | 100.00% of 500 (row-wise vs batch); n_iter_ 196 |

- Per-row preprocessing costs about 20 µs per group, because it loops over groups calling `np.median` and `std`. Vectorizing it with a padded window matrix (G_win has equal-size windows) should bring it down a lot. I have not tested that.
- HGB latency is dominated by sklearn's per-call overhead.

Fit times (A→B): P3e + LR C=0.1 2.8 s, P3e + SVM 30.1 s, P3e + HGB 92.0 s. HGB used early stopping, which is sklearn's default for more than 10k rows.

## 5. Recommendation

1. **Final model preprocessing: P3e.** In order:
   - drop the noisy columns (parameter);
   - per-row median/std standardization in G_win (20-column contiguous windows of the kept columns, split at 15|65, scale floor 0.1 × training median scale);
   - StandardScaler;
   - clip ±10;
   - train with the random group/block gain + offset augmentation.
2. **Model:**
   - **HGB** if about 8 ms per sample is acceptable: clean 97.96, stress mean 97.23, worst 68.73.
   - **Otherwise LR C=0.1:** clean 97.05, stress mean 95.15, worst 61.40, 405 µs per sample in numpy.
3. **Cost of robustness:**
   - LR: +0.30 points clean against the P0 + LR C=1 baseline (96.75 → 97.05), so no cost.
   - HGB: −0.44 points against unnormalized P0c + HGB (98.40 → 97.96), in exchange for stress mean 93.78 → 97.23 and worst 23.97 → 68.73.
4. **Do not use** the log/CLR variant (P2), family-level groups (P1c), median/IQR (P1b) or RBF-SVM without strong augmentation.

## 6. Hand-off

**T3:**
- Tune HGB (and LightGBM if installed) on P3e features. Check window width (only 20 was tested), augmentation strength and number of copies, and C for LR.
- Re-run once the noisy-column range is confirmed (`--noisy`). Changing it changes KEEP and therefore the window boundaries.
- Add McNemar between P3e + HGB, P3e + LR and P0c + HGB.
- S2_grp/S3_grp share their group partition with the augmentation, which favours augmented pipelines. Keep S2_win/S3_win/S4 as the primary robustness evidence.

**T4 (`infer.py`):**
- Store as constants: the KEEP list, the window index arrays, the per-window floors, the scaler mean/scale, the clip bound and the LR W, b (or the HGB model).
- The numpy LR path matched sklearn on 100% of 2000 rows.
- Vectorize the window step (reshape into fixed 20-column windows) to cut the 405 µs.
- Do not hard-code the +12.5 offset: per-row standardization removes it.

## 7. Limits

- The UCI layout is a hypothesis. The type checks support it, but family boundaries are not verified one column at a time.
- S1's physical propagation assumes raw minimum ≈ 0 for L/E columns, which the "min = −1, static ≈ −1" check supports. It ignores per-axis gain mixing in magnitude and angle features.
- SVM stress cells use a 1000-row subsample.
- Each worst case is a single seed. Only 20 seeds per cell were run.
