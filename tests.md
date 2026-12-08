# Experiment log: why we chose everything

Every experiment run during T1 and T2, in the order we ran them, with the numbers and the decision each one led to.

- **Data:** `data/Student_Release_v2/Device_{A,B}/train_data.csv`. A has 3604 rows, B has 3605; there are 561 features and 6 classes.
- **Validation:** leave-one-device-out. "A→B" means train on A and test on B. Accuracy is in %.
- **Source column:**
  - **verified** = re-run by the coordinator in the chat.
  - **script** = printed by the named script; re-run it to reproduce.
  - **agent** = reported by a research agent from its own script.
- Final decisions are in [`research/T2_decision.md`](research/T2_decision.md).
- **Numbers marked ⚠ leak** were measured while the noisy columns 65–265 were still included. They are inflated by a label shortcut and must not be quoted as results.

---

## Phase 1: understanding the data (T1)

### 1.1 Basic data check
| Check | Result | Source |
|---|---|---|
| Shapes | A (3604, 562), B (3605, 562): 561 features + `target`. The PDF says 562 features. | verified |
| Classes | 6, roughly balanced (about 500–700 per class per device) | verified |
| Missing values / constant columns | none | verified |

### 1.2 First baselines (StandardScaler + LogisticRegression)
| Setup | Accuracy | Source |
|---|---|---|
| 5-fold CV inside Device A | 93.62 | verified |
| Train A → test B, naive | **16.56** | verified |
| Train B → test A, naive | **17.29** | verified |
| A→B, each device standardized with its own statistics (uses test statistics) | 94.37 | verified |
| Drop columns 15–135: A→B / B→A | 94.34 / 93.87 | verified |
| Per-row centering of 15–135: A→B | 94.34 | verified |

**Why it matters:** random CV (93.6) hides a collapse to chance across devices (16.6). From here on, **every decision uses leave-one-device-out, never random K-fold.** Per-row centering reaches the same accuracy as test-set statistics without using the test set, which is why we chose **per-row processing** (one test CSV at a time).

### 1.3 The device offset (columns 15–135)
| Check | Result | Source |
|---|---|---|
| Columns with \|mean_B − mean_A\| > 1 | 121 contiguous columns, **15–135**; B − A between −12.67 and −12.31 | verified |
| Std ratio B/A in the block | 0.95–1.14, median 1.00 (no gain) | verified |
| Per-class shift vectors | correlation ≥ 0.999 (same shift for every class) | verified |
| Fitted gain / offset | gain median 0.997 (IQR 0.981–1.007, same as A-half vs A-half noise); offset −12.4968, sd 0.053 across columns | script `research/t1_analysis.py` |
| Device classifier AUC (can A vs B be told apart?) | raw **1.000** → per-row centering **0.490** (LR) / 0.4915 (HGB); null 0.5026 | script `research/t1_analysis.py` |

**Decision:** treat it as a pure calibration offset and remove it **per row**, never by hard-coding −12.5.

### 1.4 Early model checks ⚠ leak (noise block still included)
| Setup | A→B / B→A | Source |
|---|---|---|
| Per-row median/std on 15–135 + LR | 97.50 / 97.50 | verified ⚠ |
| RBF-SVM (C=10) on centered features | 98.81 / 98.95 | verified ⚠ |
| Report writer's stress test, centering only, 2 other blocks shifted | mean 69.0, worst 47.1 (with augmentation 92.5 / 91.4) | agent ⚠ superseded |
| Sitting↔Standing share of LR errors | 76% / 82% | script ⚠ |
| Hierarchy, one-vs-one, error-correcting codes for sit/stand | +0.1 to +0.7 at most | agent ⚠ |

**Why these were dropped:** they looked like big wins, but 1.5 showed they lean on the leak.

### 1.5 Discovery of the label leak (columns 65–265)
Found first by teammates' EDA, then verified here.

| Check | Result | Source |
|---|---|---|
| Per-row std over columns 136–265, classes 0–5 | A: 0.44, 1.18, 2.07, 3.04, 3.97, 4.89; B: 0.44, 1.18, 2.08, 3.03, 3.97, 4.93 | verified |
| That single number as the only feature, A→B | **98.03** | verified |
| Is it row order (time drift) instead of class? | about 3000 label changes along the rows; corr(noise, row index) = 0.009 / 0.001; corr(noise, label) = **0.992**; noise variation inside a class 6–9% | verified |
| Leak-free baseline: center 15–64 per row, drop 65–265, LR | **96.95 / 96.53** (96.89 in an independent re-run) | verified, script `research/experiments_memo/leak.py` |

**Decision:** do not use the noise. If the hidden set has it, using it gains at most about 2 points; if it doesn't, the loss could be tens of points. The PDF also lists "non-stationary noise variance" as a challenge to *handle*.

---

## Phase 2: preprocessing (T2)

### 2.1 Exactly which columns are noisy, and what the noise is
Script: `research/t2_noise/t2_noise_analysis.py`. Results: `research/t2_noise/t2_noise_findings.md`.

| Check | Result | Source |
|---|---|---|
| Class-5 minus class-0 variance excess at columns 63 / 64 / **65** / 66 … 264 / **265** / 266 / 267 | 0.11 / 0.02 / **24.0** / 24.3 … 23.3 / **22.2** / −0.03 / −0.03 | verified |
| Columns with excess > 5 | exactly **65–265**, 201 columns | verified |
| Noise std per class (from duplicate columns 200–212 vs 213–225) | 0.149, 1.102, 2.059, 3.011, 4.006, 4.986 | verified |
| Shape of the noise | Gaussian (excess kurtosis about 0), zero mean, independent per cell (\|r\| about 0.03), absolute (not scaled per column) | agent |
| Signal-to-noise ratio in those columns | median 0.0092 (A) / 0.0095 (B) | agent |
| The crude "std ratio > 3" check flagged 224 columns between 40 and 560 | the extra columns have slope ≤ 0.011: they are real activity differences, not noise | agent |

### 2.2 Drop vs denoise
Leak tests: re-noise the test rows to a wrong class's level (L1), or to the highest level (L2).

| Method | Model | Clean A→B / B→A | Under L2 | Source |
|---|---|---|---|---|
| **Drop 65–265** | LR | 96.89 / 96.59 | unchanged (never reads them) | agent |
| Drop 65–265 | SVM | 96.64 / 96.98 | unchanged | agent |
| Rebuild 65–265 from clean columns (ridge) | LR / SVM | 97.03 / 96.67, 97.23 / 97.11 | unchanged | agent |
| Keep as-is | SVM | 98.78 / 98.92 | **56.1 / 55.7** | agent |
| Divide each row by its own noise level | LR | 94.98 / 94.31 | −4 to −6 points (still leaky) | agent |
| PCA projection of the noisy block | LR | 96.92 / 96.61 | about 0 change (nothing gained) | agent |

**Decision: drop.** Rebuilding gains at most +0.6 and is untested for significance.

### 2.3 Robustness to unknown gains (choice of the P3e pipeline)
Script: `research/t2_gain/t2_gain_analysis.py`. Stress tests use 20 seeds per scenario and settings disjoint from the augmentation.

| Pipeline | Model | Clean avg | Stress mean | Stress worst | Source |
|---|---|---|---|---|---|
| P0: center 15–64 only | LR | 96.75 | 77.51 | **15.53** | agent |
| **P3e: 20-column windows median/std + clip + gain/offset augmentation** | HGB | **97.96** (97.84 / 98.09) | **97.23** | 68.73 | agent; reproduced exactly |
| P3e | LR | 97.05 (97.25 / 96.84) | 95.15 | 61.40 | agent; reproduced exactly |
| P3e without augmentation (my re-implementation) | LR / HGB | 97.48 / 97.28, 97.86 / 97.97 | — | — | verified |
| Realistic gains (±10%), any pipeline | — | barely matters (P0 still 96.35 mean) | — | — | agent |
| Rejected: log transform, whole-family groups, median/IQR, RBF-SVM | — | lower | stress mean ≤ 93.7; SVM worst 36.6 | — | agent |

**Decision:** P3e. Augmentation raised the worst case from 15.5 to 61–69 at no clean cost for LR.

### 2.4 Window width
Script: `research/t2_width/t2_width_run.py` (one width at a time). Results: `research/t2_width/width_comparison.md`.

| Width | Windows | HGB clean avg | HGB stress mean / worst | McNemar vs 20 (HGB) | LR clean avg | McNemar vs 20 (LR) |
|---|---|---|---|---|---|---|
| 10 | 36 | 97.71 | 97.06 / 61.88 | p = 0.111 | 96.71 | p = 0.057 |
| **20** | 19 | **97.96** | **97.23 / 68.73** | — | **97.05** | — |
| 30 | 13 | 98.03 | 96.97 / 49.28 | p = 0.702 | 96.64 | **p = 0.013** |
| 40 | 10 | 98.06 | 96.73 / **18.78** | p = 0.562 | 96.53 | **p = 0.001** |

**Decision: width 20**, the most robust and statistically tied for clean accuracy. Side lesson: running 4 jobs at once over-subscribed the 16 cores (load about 60) and took more than 48 minutes. Run one at a time with thread limits, each width took about 1 minute.

### 2.5 The `src/preprocess.py` module
Tests: `tests/test_preprocess.py`.

| Check | Result | Source |
|---|---|---|
| Kept columns / windows | 360 kept, none from 65–265; 19 windows cover each kept column once | verified |
| Offset/gain invariance (one window × 1.7 − 12.5) | output difference < 1e-9 above the std floor | verified |
| Single-row path vs batch | difference < 1e-9 | verified |
| Test-CSV reader | header / no header / extra `target` column / one value per line → identical vector (fixed a bug: numeric headers "0".."560" were read as data) | verified |
| **NaN bug** | 1 NaN or inf cell turned its whole 20-column window into NaN → **fixed**; now only that cell is affected | verified |
| Reproduces research numbers | LR 97.25 / 96.84, HGB 97.84 / 98.09 exactly | verified |

### 2.6 Spread estimator and training-outlier removal
Script: `research/t2_robust/robust_exp.py --set scale`. Results: `research/t2_robust/robust_results_scale.md`. Stress: 13 scenarios × 10 seeds × 2 directions.

New stress families:
- **S5:** non-stationary noise at 0.1 / 0.3 / 0.5 / 1.0 × column std.
- **S6:** spikes in 1% or 5% of cells.
- **S7:** missing cells or windows (NaN, some inf).

| Config | HGB clean | McNemar vs base | HGB stress mean / p5 | LR clean | Verdict |
|---|---|---|---|---|---|
| **base (std)** | **97.96** | — | **93.12 / 72.30** | 97.05 | reference |
| MAD | 97.39 | p < 0.001 | 91.69 / 64.60 | 96.19 | reject |
| IQR | 97.54 | p = 0.009 | 92.97 / 71.55 | 96.09 | reject |
| max(std, MAD) | 98.04 | p = 0.53 | 93.19 / 72.44 | 96.95 | reject (no gain) |
| Isolation Forest removes 1% | 97.86 | p = 0.52 | 92.86 / 70.76 | 96.89 | reject |
| Isolation Forest removes 5% | 97.68 | p = 0.06 | 92.53 / 71.17 | 96.86 | reject |

How the base pipeline handles each new stress family:

| Family | HGB | LR | Takeaway |
|---|---|---|---|
| Missing values (S7) | 95.0–97.9 | 93.3–97.0 | handled well, thanks to the NaN fix |
| Spikes (S6) | 96.8 at 1%, 88.8 at 5% | 90.6 at 1%, **67.4** at 5% | LR is fragile to spikes |
| Noise (S5) | 95.2 at 0.1, **71.4** at 1.0 | 92.4 at 0.1, 74.1 at 1.0 | noise is the main weakness |

All from the script.

### 2.7 Noise augmentation and clipping
Script: `research/t2_robust/robust_exp.py --set noiseclip`. Results: `research/t2_robust/robust_results_noiseclip.md`.

| Config | HGB clean | McNemar vs base | HGB stress mean / **p5** | LR clean (McNemar) | Verdict |
|---|---|---|---|---|---|
| base | 97.96 | — | 93.12 / 72.30 | 97.05 | reference |
| **noise aug 0.05** | **97.92** | **p = 0.84** | **93.61 / 75.51** | 96.82 (p = 0.076) | **ADOPT for HGB** |
| noise aug 0.2 | 97.59 | p = 0.016 | 93.89 / 80.21 | 96.52 (p = 0.001) | reject |
| noise aug 0.5 | 97.41 | p = 0.001 | 94.31 / 84.52 | 95.84 | reject |
| clip inside windows, k = 3 | 97.70 | p = 0.078 | 92.94 / 72.61 | 96.39 | reject (spikes improve, noise worse) |
| clip inside windows, k = 5 | 97.59 | p = 0.008 | 92.92 / 72.45 | 96.48 | reject |
| **naive raw clip to training range** | **78.82** (B→A 64.54) | p < 0.001 | 75.28 / 59.64 | 73.21 | reject: clips the other device's offset block |
| noise 0.2 + window clip 5 | 97.21 | p < 0.001 | 93.57 / 77.02 | 94.99 | reject |

All from the script. In-window clipping keeps exact invariance (difference 3e-13, verified).

### 2.8 Feature selection, projections and the leakage check (E0 / E6 / E8)
Script: `research/t2_fs/fs_exp.py`. Results: `research/t2_fs/fs_results.md`. Selectors are fitted inside each fold on the training device only. Stress here is a subset of 6 scenarios × 5 seeds.

**E0: shuffled labels**

| Model | A→B | B→A |
|---|---|---|
| LR | 19.81 | 18.23 |
| HGB | 17.98 | 18.20 |

This is chance level (the largest class is about 19.5%), so there is **no leakage**.

**E6: selection (HGB; reference with all 360 features: clean 97.96, stress mean 96.25, p5 91.48)**

| Method | k = 30 | 60 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| ANOVA-F | 91.30 | 94.34 | 96.07 | 96.44 | 96.88 |
| Mutual information | 92.16 | 95.10 | 96.02 | 96.34 | 97.00 |
| **L1-logistic** | 96.25 | 97.39 | 97.60 | **97.96 (p = 1.0)** | 97.77 |
| mRMR | 94.12 | 95.94 | 97.27 | 97.74 | 97.97 |
| Random order (3 seeds) | 90.6–92.9 | 94.5–95.9 | 96.4–97.0 | 97.1–97.3 | 97.4–97.8 |

**E8: projections (HGB clean avg)**

| Projection | Result |
|---|---|
| PCA alone, 10 / 20 / 50 / 100 components | 92.23 / 94.24 / 95.27 / 95.60 |
| PCA appended to the 360 features | 97.99–98.04 (p ≥ 0.51, neutral) |
| LDA alone | 96.42 |
| LDA appended | 97.41 (p = 0.003, worse) |

LR shows the same picture: only L1 with k = 150 or 200 and PCA-appended match 360.

Selection agreement between folds (Jaccard at k = 200): ANOVA-F 0.90, MI 0.82, mRMR 0.74, L1 0.69.

**Decision: keep all 360 features.** ANOVA-F and MI are often worse than random, because they pick redundant columns. L1-150 is equivalent, but by E10 it does not make HGB faster.

### 2.9 Stability, importance and latency (E5 / E9 / E10)
Script: `research/t2_fs/report_exp.py`. Results: `research/t2_fs/report_results.md`.

| Experiment | Result |
|---|---|
| **E5:** stability of the noise rule (A only, B only, 100 bootstraps) | always exactly 65–265; A and B identical; **Nogueira Φ = 1.000** |
| **E5:** stability of the offset rule (50 bootstrap pairs) | always exactly 15–135; **Φ = 1.000** |
| **E9:** importance by window (HGB, held-out accuracy drop) | cols 551–560: **22.4** (A→B model) vs 0.25 (B→A); cols 35–54: 2.7 vs **9.5**; all others ≤ 1.5. In-sample ≈ held-out, so no leak signature |
| **E10:** latency per row (µs, median) | read CSV 19,625 (outside the timer); `transform_row` 375; LR numpy 3; LR sklearn 36; HGB 6,871 → **5,310 with 1 thread**; `assume_finite` makes no difference |

---

## Summary: what was chosen and why

| Choice | Deciding evidence |
|---|---|
| Leave-one-device-out validation, per-row processing | 1.2: random CV 93.6 vs cross-device 16.6 |
| Drop columns 65–265 | 1.5, 2.1, 2.2, E5: label leak (98% from one number), exact boundaries, Φ = 1 |
| Per-row window median/std, no hard-coded offset | 1.3, 2.3: device AUC 1.0 → 0.49; invariance test |
| Width 20 | 2.4 |
| std spread, no outlier removal | 2.6 |
| Gain/offset augmentation | 2.3: worst case 15.5 → 61–69 |
| Noise augmentation 0.05 (HGB only) | 2.7: p5 +3.2 at no clean cost |
| No raw or in-window clipping | 2.7 |
| All 360 features, no PCA / LDA | 2.8, 2.9 |
| NaN/inf guard | 2.5 |
