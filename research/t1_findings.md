# T1 Step 1 findings: checking the device-shift facts on our data

Script: `research/t1_analysis.py` (fixed seeds, last run took 320 s on 16 cores). Data: local `Device_A/train_data.csv` (3604 rows) and `Device_B/train_data.csv` (3605 rows) only.
All numbers below are copied from the script's stdout. Every preprocessing step in the script is per-row or fitted on training data only.
Notation: "block" = features 15-135 (121 columns). "Centering" = subtract the row's own median over the block from the block columns.

## Summary

- **Centering removes the device signal.** Device-classifier ROC-AUC is 1.0000 on raw features (LR and HGB). After centering it is 0.4901 (LR) and 0.4915 (HGB), which is inside the label-permutation null (LR null mean 0.5026, max 0.5159). Dropping the block gives the same result (0.4954 / 0.4986). No single feature separates the devices after centering: the highest univariate AUC is 0.520.
- **The shift is a pure offset with no gain.** On class-matched quantiles, the fitted gain `a` in the block has median 0.997 (IQR 0.981-1.007). That is as close to 1 as an A-half vs A-half split gives (median 0.994, IQR 0.971-1.014). The offset `b` has median -12.431. Fitting a gain improves the RMSE by only a factor of 1.012. The per-row std of the block has a B/A ratio of 0.9928.
- **The offset is uniform across the block.** The column offsets (mean_B - mean_A) have mean -12.4968, sd 0.0530 and range 0.3561. Per class, the block offset is between -12.4857 and -12.5148. The best 2-segment split hardly lowers the SSE (0.3396 -> 0.3355). So there are no offset sub-blocks. There is a **scale** sub-structure, though: columns 15-64 have std median 0.317 and columns 65-135 have std median 3.126.
- **The block is not a correlation block.** Mean |r| inside the block is 0.082. It is spread over 86 correlation clusters (cut at |r|>=0.5). It is a device-shift block, not a feature-family block.
- **Remaining errors are almost all Sitting/Standing.** After centering, A->B accuracy is 0.9434 and B->A is 0.9356. Sitting<->Standing confusions are 76% and 82% of all errors.
- **Stress test.** With the training augmentation (iv/v), worst-case accuracy on unseen synthetic shifts is much better than without it. Per-row **standardization** (median/IQR or median/std), unlike centering, is exactly robust to a common gain+offset on the block. It keeps 0.94-0.97 there, while centering alone falls to a worst case of 0.6413 / 0.7564. Most robust overall: **(v-a) median/IQR standardization + augmentation**. It has the best mean and worst case in the "full" scenario in both directions (0.8576 / 0.4705 and 0.8363 / 0.5649), with (v-b) close behind. On a block-wide gain, standardization without augmentation (iii-b) is best (0.974). Unexpected result: **(iii-b) median/std standardization gives the best clean cross-device accuracy (0.9750 in both directions)**, compared with 0.9434 / 0.9356 for centering.

---

## 1a. Adversarial validation (device classifier)

5-fold stratified CV, ROC-AUC. LR = StandardScaler + LogisticRegression. HGB = HistGradientBoosting (early stopping; LightGBM is not installed).

| features | LR AUC | HGB AUC |
|---|---|---|
| raw | 1.0000 | 1.0000 |
| block centered | 0.4901 | 0.4915 |
| block dropped | 0.4954 | 0.4986 |
| block only, centered | 0.4907 | - |
| rest only (440 features) | 0.4954 | - |

Label-permutation null (device labels shuffled; 20 repeats for LR, 10 for HGB):

| features | LR null mean / sd / max | LR perm p | HGB null mean / sd / max | HGB perm p |
|---|---|---|---|---|
| raw | 0.5031 / 0.0069 / 0.5129 | <=0.048 | 0.4974 / 0.0112 / 0.5149 | <=0.091 |
| centered | 0.5026 / 0.0088 / 0.5159 | <=0.810 | 0.5033 / 0.0050 / 0.5116 | <=1.000 |
| dropped | 0.5005 / 0.0104 / 0.5321 | <=0.857 | 0.5029 / 0.0056 / 0.5118 | <=0.818 |

For raw features, the p-value is just the smallest value possible with n repeats, 1/(n+1). The observed AUC of 1.0 is far above every null draw.

**Decision implication:** After centering, neither a linear nor a tree model can tell the devices apart better than chance. No other feature group needs device correction for A vs B. Centering and dropping are equivalent on this test, so the choice between them rests on accuracy and robustness (1f).

## 1b. Hidden shifts after centering

- Raw |SMD| (standardized mean difference): block median 4.068, rest median 0.017.
- Centered |SMD| (all classes pooled): median 0.017, 95th pct 0.044, max 0.065. No feature is above 0.2. Block: median 0.016, max 0.057. Rest: median 0.017, max 0.065.
- Centered, max over classes of the class-conditional |SMD|: median 0.088, 95th pct 0.137, max 0.212. Only 1 feature is above 0.2 (feature 309, upstairs).
- Reference: two random halves of A give |SMD| median 0.037, max 0.119. The A-vs-B differences after centering are therefore at sampling-noise level. (The class-conditional values use smaller groups, so they are noisier.)
- Top features by centered |SMD|: 147(+0.07), 293(+0.06), 181(-0.06), 165(-0.06), 102(-0.06), ... All are tiny.
- Device-LR top |coef|: 8, 349, 348, 426, 517, ... 13 of the top 50 are in the block (the block is 21.6% of features). The classifier's AUC is about 0.49, so these coefficients fit noise.
- HGB permutation importance (one fold, fold AUC 0.4913): the largest AUC drop is 0.0078 (feature 142). 2 features have a drop above 0.005.
- Univariate device AUC (centered): median 0.504, max 0.520 (feature 181). 0 features are above 0.6.
- Correlation clustering (average linkage on 1-|r|, using the mean of the within-A and within-B correlations):
  - cut 0.3 (|r|>=0.7): 296 clusters, 10 with >=5 features, largest 145. The block spans 99 clusters.
  - cut 0.5 (|r|>=0.5): 259 clusters, 4 with >=5 features, largest 231. The block spans 86 clusters, and 3 of those clusters also contain features outside the block.
  - Mean |r|: inside the block 0.082; block-rest 0.113; inside the rest 0.262.
  - Saved to `research/feature_blocks.csv` (cut 0.5).
- The only contiguous run of raw |SMD|>1 is (15, 135).

**Decision implication:** No hidden shift besides the block needs correction. T2 does not need per-row correction for any other block. Correlation clusters do not line up with the shifted block, so T2 should define "blocks" by the observed device shift (15-135), not by correlation structure.

## 1c. Offset vs gain (B_q ~ a * A_q + b, class-matched quantiles 5%..95%, raw data)

| | a median [IQR] | a min / max | frac abs(a-1) < 0.05 / 0.10 / 0.20 | b median [IQR] | fit R^2 median |
|---|---|---|---|---|---|
| block 15-135 | 0.997 [0.981, 1.007] | 0.879 / 1.058 | 0.94 / 0.98 / 1.00 | -12.431 [-12.583, -12.278] | 0.9941 |
| rest | 1.003 [0.990, 1.022] | 0.796 / 1.188 | 0.87 / 0.95 / 1.00 | 0.002 [-0.011, 0.026] | 0.9947 |

- Block: b/std_A median is -4.113. Every column has abs(b/std) > 0.2. Rest: b/std_A median is 0.003. 17% of rest columns have abs(b/std) > 0.2. When a is not exactly 1, b also absorbs a·mean, so this fraction overstates the true offsets. Compare the raw rest |SMD| median of 0.017 in 1b.
- Block: RMSE of the pure-offset model divided by RMSE of the affine model, median over columns, is 1.012. The pure-offset RMSE in std units has median 0.0676.
- Reference, A-half vs A-half: a median 0.994, IQR [0.971, 1.014], frac abs(a-1) < 0.10 = 0.95.

**Decision implication:** a ≈ 1 within sampling noise, so the real A->B shift is a pure offset and centering is enough for the real data. Standardizing by per-row scale is only needed to protect against gain changes on *future* devices (see 1f).

## 1d. Uniformity of the offset inside 15-135

- Column offsets mean_B - mean_A: mean -12.4968, sd 0.0530, min -12.6688 (feature 126), max -12.3127 (feature 102), range 0.3561.
- Neighbours: feature 14 -> -0.0076, feature 136 -> -0.0397. Max |mean diff| outside the block is 0.2023.
- Per-class block offset: walking -12.4975 (sd 0.0124), upstairs -12.5087 (0.0532), downstairs -12.5148 (0.0942), sitting -12.4930 (0.1186), standing -12.4929 (0.1533), laying -12.4857 (0.1927).
- Per-row block median: A mean 12.2311 (sd 0.1718), B mean -0.2652 (sd 0.1698), difference -12.4963. Per-row block std: A 2.1471, B 2.1317, ratio 0.9928.
- Largest |consecutive difference| of column offsets is 0.2477 (between features 116 and 117); the mean is 0.0499. The best 2-segment split (at feature 104) lowers the SSE from 0.3396 to 0.3355 (segment means -12.4933 / -12.5066). So there are no offset sub-blocks.
- After centering, the column mean difference inside the block has mean -0.0005 and max |.| 0.1836. The max |SMD| is 0.057.
- **Scale sub-structure (std of device A's columns):** the largest log-std jump is between features 64 and 65.
  - Columns 15-64: std median 0.317 (min 0.064, max 0.686).
  - Columns 65-135: std median 3.126 (min 3.011, max 3.260).
  - Outside the block, std median is 0.327, and 130 columns have std > 2.
- The per-row block median has sd 0.172. Centering therefore adds about 0.17 of row-level noise to every block column, including columns whose own std is as low as 0.064.
- Correlation clusters along the block: 100 contiguous runs and 86 distinct clusters. The clusters with >=5 columns (156, 161, 172) all have offset ≈ -12.50 (sd ≤ 0.0184).

**Decision implication:** One constant offset (≈ -12.50) per row explains the block, which supports the exact-invariance argument. One caveat for T2: the block mixes low-variance (15-64) and high-variance (65-135) columns. Row statistics are dominated by 65-135 and add noise to 15-64. Possible follow-up for T2 (not tested here): compute the row median from a subset of columns, or center each scale sub-block separately.

## 1e. Cross-device error map after centering (StandardScaler + LR)

**A->B: accuracy 0.9434**
Recall: walking 0.993, upstairs 0.972, downstairs 0.961, sitting 0.895, standing 0.849, laying 0.991.

| true \ pred | walk | up | down | sit | stand | lay |
|---|---|---|---|---|---|---|
| walking | 593 | 2 | 2 | 0 | 0 | 0 |
| upstairs | 11 | 549 | 4 | 0 | 1 | 0 |
| downstairs | 8 | 11 | 488 | 0 | 1 | 0 |
| sitting | 0 | 0 | 0 | 553 | 65 | 0 |
| standing | 0 | 2 | 0 | 91 | 521 | 0 |
| laying | 0 | 0 | 0 | 4 | 2 | 697 |

Top confusions: standing->sitting 91, sitting->standing 65, upstairs->walking 11, downstairs->upstairs 11, downstairs->walking 8. Total errors 204, of which 76% are sitting<->standing.

**B->A: accuracy 0.9356**
Recall: walking 0.990, upstairs 0.975, downstairs 0.975, sitting 0.859, standing 0.846, laying 0.992.

| true \ pred | walk | up | down | sit | stand | lay |
|---|---|---|---|---|---|---|
| walking | 592 | 1 | 5 | 0 | 0 | 0 |
| upstairs | 5 | 511 | 7 | 0 | 1 | 0 |
| downstairs | 2 | 11 | 497 | 0 | 0 | 0 |
| sitting | 0 | 2 | 0 | 535 | 86 | 0 |
| standing | 0 | 2 | 0 | 105 | 589 | 0 |
| laying | 0 | 0 | 0 | 3 | 2 | 648 |

Top confusions: standing->sitting 105, sitting->standing 86, downstairs->upstairs 11, upstairs->downstairs 7, walking->downstairs 5. Total errors 232, of which 82% are sitting<->standing.

**Decision implication:** Sitting/Standing is clearly the main weakness. Fixing it (gravity-angle features, a pairwise specialist) is the biggest accuracy lever for T3. Upstairs/downstairs/walking confusions are minor.

## 1f. Stress test with augmentation-disjoint synthetic device C

Setup (as implemented in the script):
- **Training augmentation:** seed set S_train = 12345..12346, 2 augmented copies plus the original. Each row gets 1-3 random contiguous blocks of length 20-60, anywhere in the 561 features. Each block gets offset U(-3,3)·feature_std and gain U(0.8, 1.25), with x' = g·x + o·std.
- **Synthetic device C (test):** built from the held-out real device. 20 seeds (1000..1019, offset by 100 per scenario), disjoint from S_train. Each seed is one fixed transform applied to all rows. The transform has 3 random contiguous blocks of length 10-120, with gain log-U(0.5, 2.0) and offset U(-6, 6)·std, plus N(0, 0.05·std) noise on every row. Scenarios:
  - **full:** gain and offset;
  - **gain-only**;
  - **offset-only**;
  - **block15-135:** one gain and one offset (U(-6,6)·median block std) on the whole block, plus noise. This is the case the invariance argument covers.
- **Clean:** the real held-out device, with no synthetic shift.

Model: StandardScaler + LR in all cases. Each cell shows the **mean / worst** accuracy over the 20 seeds.

**Train A -> test C built from B**

| method | clean | full | gain-only | offset-only | block15-135 |
|---|---|---|---|---|---|
| (i) baseline | 0.1656 | 0.1669 / 0.1656 | 0.1658 / 0.1656 | 0.1804 / 0.1656 | 0.3003 / 0.1656 |
| (ii) center | 0.9434 | 0.5482 / 0.1656 | 0.7469 / 0.5054 | 0.4851 / 0.1703 | 0.8493 / 0.6413 |
| (iii-a) std (median/IQR) | 0.9476 | 0.5767 / 0.1745 | 0.8327 / 0.6358 | 0.5263 / 0.1872 | 0.9473 / 0.9448 |
| (iii-b) std (median/std) | **0.9750** | 0.5395 / 0.1720 | 0.8204 / 0.3958 | 0.5369 / 0.2064 | **0.9744 / 0.9728** |
| (iv) center + aug | 0.9359 | 0.8478 / 0.4399 | 0.9117 / 0.8585 | 0.8254 / 0.5487 | 0.9310 / 0.9184 |
| (v-a) std (IQR) + aug | 0.9426 | **0.8576 / 0.4705** | **0.9212 / 0.8718** | **0.8421** / 0.6693 | 0.9416 / 0.9398 |
| (v-b) std (std) + aug | 0.9456 | 0.8424 / 0.4602 | 0.9189 / 0.8441 | 0.8349 / **0.6813** | 0.9456 / 0.9434 |

**Train B -> test C built from A**

| method | clean | full | gain-only | offset-only | block15-135 |
|---|---|---|---|---|---|
| (i) baseline | 0.1729 | 0.1729 / 0.1729 | 0.1729 / 0.1729 | 0.1729 / 0.1729 | 0.1778 / 0.1729 |
| (ii) center | 0.9356 | 0.5492 / 0.1659 | 0.7052 / 0.3327 | 0.5570 / 0.1693 | 0.8766 / 0.7564 |
| (iii-a) std (median/IQR) | 0.9420 | 0.5958 / 0.3094 | 0.7041 / 0.2314 | 0.5918 / 0.2103 | 0.9418 / 0.9401 |
| (iii-b) std (median/std) | **0.9750** | 0.5583 / 0.2006 | 0.6894 / 0.1931 | 0.5673 / 0.1948 | **0.9742 / 0.9725** |
| (iv) center + aug | 0.9323 | 0.7678 / 0.3049 | 0.8752 / 0.2672 | 0.8392 / 0.3768 | 0.9280 / 0.9198 |
| (v-a) std (IQR) + aug | 0.9356 | **0.8363 / 0.5649** | 0.8964 / 0.5072 | **0.8526 / 0.6079** | 0.9350 / 0.9323 |
| (v-b) std (std) + aug | 0.9417 | 0.8171 / 0.4759 | **0.9080 / 0.6199** | 0.8360 / 0.4298 | 0.9418 / 0.9376 |

Observations:
- **Gain on the block (block15-135 scenario).** Centering loses accuracy: mean 0.8493 / 0.8766, worst 0.6413 / 0.7564. Both standardizations lose nothing compared with clean: (iii-a) 0.9473 / 0.9418 and (iii-b) 0.9744 / 0.9742, with worst cases within 0.003 of the mean. This matches the claim that standardization is exactly invariant to a·x + b with a > 0.
- **Random blocks anywhere (full, offset-only).** Without augmentation, every per-row method collapses: worst case 0.17-0.31, mean 0.49-0.60. These shifts hit columns outside 15-135, which no per-row block operation can fix.
- **Augmentation raises both mean and worst case a lot.** For example, A->C full goes from 0.5482 / 0.1656 for (ii) to 0.8478 / 0.4399 for (iv). It costs 0.3-3.3 points of clean accuracy (for example, (iii-b) 0.9750 -> (v-b) 0.9456 A->B, 0.9750 -> 0.9417 B->A).
- **Worst cases stay low under the strongest disjoint shifts.** Even the best method only reaches 0.4705 / 0.5649 worst-case in the full scenario. The numbers depend on the synthetic-device design chosen here: 3 blocks per device, gain range 0.5-2.0, offsets up to ±6 std. I have not verified how realistic that design is; it is an input for gap 2b.

**Decision implication:** Use per-row **standardization** of 15-135 rather than plain centering. It is equal or better on clean data and immune to block-wide gain. Add training augmentation for robustness to shifts on other columns. (v-a) median/IQR + aug is the most robust overall, while (iii-b) median/std gives the best clean accuracy (0.9750). This contradicts any single "92.5%" stress-test headline: the result depends heavily on the shift design, so T3 should report mean + worst case per scenario. Open question for T2/T3 (not investigated here): why (iii-b) gains about 3 points on clean cross-device accuracy over centering. One candidate is the scale sub-structure in 1d.

## 1g. Figures

matplotlib 3.11.2 is installed. Saved in `research/figures/`:
- `t1_smd_per_feature.png`: (mean_A - mean_B)/pooled std against feature index, raw vs centered. In the raw curve, the block shows up as a plateau and spikes inside 15-135; the spikes come from the low-variance columns 15-64. After centering the curve is flat.
- `t1_pca_tsne_device.png`: PCA (all rows) and t-SNE (2400-row subsample) coloured by device. Raw data shows two separate device clusters; after centering the devices fully overlap.
- `t1_confusion_centered.png`: A->B and B->A confusion heatmaps after centering.
- `t1_stress_test.png`: grouped bars (mean accuracy) with worst-seed ticks, per scenario and method, for both directions.

**Decision implication:** The SMD plot and the before/after PCA/t-SNE are ready-made report figures for the "shift found and removed" story (T2 checklist item).
