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

## Phase 3: model (T3)

All T3 runs use `research/t3_models/harness.py`. The setup:
- the final T2 pipeline, with noise augmentation 0.05;
- both directions;
- all 13 stress scenarios × 10 seeds;
- latency = median single-row `predict` with 1 thread, on the A→B model.

**Sanity check:** the harness reproduces the T2 numbers exactly (97.92 / 93.61 / 75.51).

**How tree counts were tested:** curves were read with `staged_predict`. A model cut to k trees gives the same probabilities as one trained with `max_iter=k` (checked).

Scripts: `research/t3_models/t3_hgb.py --stage …` and `summary.py`. Results: `research/t3_models/results/stage*.md` and `summary.md`.

### 3.1 Step 1: how many trees (early stopping)
| Option | Trees | Clean | Stress mean / p5 | Latency µs | Verdict vs R0 |
|---|---|---|---|---|---|
| R0: T2 baseline (`max_iter=300`, auto early stopping) | 169 / 100 | 97.92 | 93.61 / 75.51 | 4,758 | reference |
| (a) no early stopping, 100 trees | 100 | 97.84 (p=0.52) | 93.35 / 75.05 | 2,922 | EQUIV, **chosen** (≥20% faster) |
| (a) no early stopping, 200 trees | 200 | 98.00 | 93.73 / 75.61 | 5,809 | EQUIV |
| (b) grouped early stopping, patience 10 | 80 / 82 | 97.59 (p=0.004) | 92.97 / 73.89 | 2,389 | WORSE |
| (b) grouped early stopping, patience 30 | 100 / 102 | 97.71 (p=0.072) | 93.17 / 74.53 | 2,838 | WORSE |

- **Finding:** sklearn turns early stopping on automatically, because 10,812 augmented rows is more than 10,000. It then validates on a random 10% of the augmented rows, so near-copies of training rows end up in its validation set, and it stopped at different points in the two directions (169 vs 100).
- **Grouped early stopping** stops too early.
- **Decision:** use a fixed number of trees, with early stopping off.

### 3.2 Step 2a: learning rate × trees
- lr 0.05 needs 200 or more trees to match.
- **lr 0.2 with 50 trees** equals the reference: 97.86 clean, 93.35 / 75.10 stress, **1,531 µs** (twice as fast). It was chosen.
- No setting raised p5 by 1 point.

### 3.3 Step 2b: tree size
- **Shallow trees (`max_depth=4`) are the first real robustness gain.**
- **Chosen:** 7 leaves, depth 4, 200 trees. Clean 98.07 (p=0.13 vs reference), stress 94.06 / **76.99** (p5 +1.9). ADOPT.
- **Latency depends on the number of trees (about 29 µs each), not on their size.**

### 3.4 Step 2c: regularization
- L2 = 10 is clearly worse (p ≤ 0.005). L2 = 1 is no better.
- `min_samples_leaf` changes little.
- **Chosen as equivalent and faster:** `min_samples_leaf=100` with 100 trees (97.91, 93.78 / 76.49, 2,934 µs).

### 3.5 Step 2d: `max_bins` and `max_features`
- **Both help robustness:** coarser bins (32/64), and random feature subsets per split (0.3/0.5).
- **Chosen by the rule:** `max_features=0.3` with 250 trees. Clean 97.88, stress 94.25 / **78.13**, 7,068 µs.

### 3.6 Finalists compared directly with R0 (`summary.md`)
| Candidate | Clean (McNemar vs R0) | Stress mean / p5 | Latency µs | Verdict |
|---|---|---|---|---|
| R0 T2 baseline | 97.92 | 93.61 / 75.51 | 4,758 | reference |
| lr 0.2, 50 trees | 97.86 (p=0.72) | 93.35 / 75.10 | 1,531 | EQUIV (3× faster) |
| depth 4, 7 leaves, 200 trees | 98.07 (p=0.28) | 94.06 / 76.99 | 5,845 | ADOPT |
| + `min_leaf=100`, `max_bins=64`, 100 trees | 97.85 (p=0.66) | 93.72 / 76.83 | 2,826 | ADOPT |
| + `min_leaf=100`, `max_features=0.3`, 75 trees | 97.64 (p=0.054) | 93.66 / 77.20 | 2,197 | ADOPT (clean borderline) |
| + `min_leaf=100`, `max_features=0.3`, 250 trees (end of the chain) | 97.88 (p=0.83) | 94.25 / **78.13** | 7,068 | ADOPT |

**Caveats:**
- 356 candidates were scored on the same two folds, so the winner's numbers are optimistic. p5 differences of about 0.5 are within noise.
- Each candidate was trained with a single `random_state` and augmentation seed. That matters for `max_features`, which is random.

### 3.7 Seed check of the finalists (`seed_check.py`, `results/seed_check.md`)
Setup: 5 seeds. Each seed changes both the augmentation seed and the model `random_state`. Differences are paired with R0 trained on the same seed.

| Model | Clean | Stress mean | p5 | Δp5 vs R0 (min..max) | Verdicts vs R0 |
|---|---|---|---|---|---|
| R0 T2 baseline | 97.87 ± 0.12 | 93.50 ± 0.13 | 75.54 ± 0.66 | — | — |
| fast: lr 0.2, 50 trees | 97.76 ± 0.08 | 93.24 ± 0.07 | 75.63 ± 0.44 | +0.09 (−0.41..+0.87) | 3 EQUIV, 2 WORSE (stress mean −0.3 to −0.4) |
| balanced: depth 4, `max_bins=64`, 100 trees | 97.87 ± 0.11 | 93.94 ± 0.15 | 77.60 ± 0.49 | **+2.06 (+1.32..+3.03)** | **5/5 ADOPT** |
| robust: depth 4, `max_features=0.3`, 250 trees | 98.00 ± 0.13 | 94.42 ± 0.13 | 78.47 ± 0.25 | **+2.93 (+2.62..+3.92)** | 4 ADOPT, 1 "WORSE" |

**How to read the results:**
- **The robustness gains are real.** Every seed shows p5 at least 1.3 points higher for "balanced" and at least 2.6 higher for "robust".
- **The one "WORSE" for robust is an artifact of the rule.** On seed 4 its clean accuracy was significantly **better** (+0.30, p = 0.02). The two-sided clean check counts any significant difference as a failure, even an improvement.
- **The fast model only matches R0**: no robustness gain, at a third of the latency.

### 3.8 Raising p5 with training noise (`p5_exp.py`, `results/p5_exp.md`)
**Why:** p5 is set almost entirely by S5 noise 1.0, where the baseline scores 75.1 against 93.7–97.9 on the other scenarios. The training noise uses the same Gaussian generator as S5, so a gain on S5 could be circular.

**Guard:** three noise types that are never used in training or tuning:
- H1: Laplace noise, 0.5;
- H2: Student-t noise with 3 degrees of freedom, 0.5;
- H3: Gaussian noise 1.0 on a random 30% of the columns.

A variant only counts if its held-out noise score does not get worse.

**Setup:** 3 seeds, compared pairwise with "base" (noise 0.05) for the same model and seed.

**Variants:**
- noise 0.1 / 0.2 / 0.3 on both copies;
- "mix": the 2 current copies plus 1 extra copy with heavy noise of 0.3 / 0.5 / 1.0.

| robust model (depth 4, `max_features=0.3`, 250 trees) | Clean | Δclean | Stress mean | p5 (Δ) | Held-out noise (Δ) | Verdicts |
|---|---|---|---|---|---|---|
| base (noise 0.05) | 97.93 | — | 94.36 | 78.34 | 92.73 | — |
| noise 0.2 | 98.04 | +0.11 | 94.90 | 82.26 (+3.9) | 93.86 (+1.13) | 3/3 ADOPT |
| noise 0.3 | 98.01 | +0.08 | 94.98 | 83.50 (+5.2) | 94.06 (+1.33) | 3/3 ADOPT |
| mix, noise 0.3 | 98.07 | +0.13 | 95.02 | 82.66 (+4.3) | 93.89 (+1.16) | 3/3 ADOPT |
| **mix, noise 0.5** | **97.96** | +0.02 | **95.18** | **84.70 (+6.4)** | **94.03 (+1.30)** | 3/3 ADOPT |
| mix, noise 1.0 | 97.79 | −0.15 | 95.04 | 86.17 (+7.8) | 93.58 (+0.85) | 3/3 ADOPT |

**The balanced model behaves the same way, with slightly lower numbers:**
- mix 0.5: clean −0.15, p5 83.76 (+6.4), held-out noise +1.39.
- mix 1.0 and noise 0.3 each fail the rule on 1 of 3 seeds, because of clean accuracy.

**Findings:**
1. **More training noise now helps without costing clean accuracy.** In T2, with deep trees, noise 0.2 or more cost clean accuracy. With the new shallow trees it doesn't.
2. **The gains also show on noise types never seen in training** (+0.85 to +1.4 on H1–H3), so they are not purely circular.
3. **Mix 1.0 gives the highest p5, but it is the most circular choice.** Its gain on held-out noise is smaller (+0.85), clean accuracy is lower, and it loses on S3 (gain+offset) and S7 (3 missing windows).
4. **Mix 0.5 keeps clean accuracy and gives the biggest held-out noise gain** among the high-p5 options.

### 3.9 RBF-SVM (research, grid search, variants, confirmation)
**Research:** `reports/RBF-SVM research.md`, written by a research subagent. It covers Hsu, Chang & Lin's coarse-to-fine grid, virtual support vectors, support-vector count and latency, Nyström, and calibration.

**Code** (all in `research/t3_models/`):
- `svm_fast.py`: a numpy predictor, batched and single-row. Its labels are **identical to `SVC.predict`**: 3,604/3,604 rows, plus 2,000/2,000 in float32. Batched prediction is 10–15× faster.
- `svm_search.py`: phases A and B.
- `svm_variants.py`: C1–C4.
- `svm_stageD.py`.
- `svm_confirm.py`.

Results are in `results/svm_*.md`. During screening the stress set was 13 scenarios × 3 seeds; the confirmation uses 10 seeds.

| Step | What | Key result |
|---|---|---|
| A | No augmentation; log2 C −3…13 × log2 γ −15…−3 (63 cells) | Best clean of any model: **98.20** (C 2¹, γ 2⁻⁹, 1,271 SVs), but stress **p5 25**. Smaller γ is more robust (γ 2⁻¹³: p5 73, clean 97.6) |
| B | base / mix 0.5 augmentation, 5×5 grid around A's best | mix 0.5 at C 2⁴, γ 2⁻⁹: clean 97.71, p5 77.1. Weak spot found: **spikes 5% at 66–78** (HGB about 91), because RBF uses squared distance, so one outlier cell dominates |
| C1 | Squash the SVM input after the pipeline: clip 10/5/4/3, tanh 3/2 | **clip ±3: p5 77.4 → 85.4 (+7.9), spikes about 77 → 86, clean unchanged** |
| C2–C4 | Extended and fine grid (C 2¹–2⁹, γ 2⁻¹³–2⁻⁷, clip 3/2.5/2/1.5) | Flat optimum (clean 97.8–97.96, p5 85–87). It peaks around clip 1.5–2, γ 2⁻⁸ to 2⁻⁷·⁵; γ 2⁻⁷ declines again (converged) |
| D: noise | mix 0.3 / 1.0 / base vs mix 0.5 | mix 0.3: clean +0.14 (p=0.03) but p5 −1.5. mix 1.0: clean −0.15. base: p5 −4.2. **mix 0.5 kept** |
| D: class weights | `class_weight="balanced"` | identical (classes are nearly balanced) |
| D: virtual SVs | fit on clean data, augment only the 1,554 SVs, refit (8.3k rows instead of 14.4k) | clean 97.89 (p=0.20), p5 −1.0, held-out −0.6, **about 30% fewer SVs**. Faster, slightly less robust |
| D: sit/stand | a second SVM for sitting/standing only | +0.07 (p=0.44): no gain |
| D: Nyström + LR | 500 / 1,500 components | 95.95 / 96.48 (p<0.001): the approximation loses too much |

**Confirmation:** 3 seeds; full stress (13 × 10 × 2) plus held-out noise; the same augmented data as the HGB.

| Model | Clean | Stress mean | Stress p5 | Held-out noise | McNemar vs HGB | Latency per sample (1 thread) |
|---|---|---|---|---|---|---|
| HGB robust + mix 0.5 | 97.96 ± 0.08 | **95.18** | 84.70 | **94.03** | — | 7.6–7.7 ms |
| **SVM: C 2³, γ 2⁻⁸, clip ±2, mix 0.5** | **97.91 ± 0.04** | 95.03 | **86.80** | 93.52 | p = 1.0 / 1.0 / 0.39 (equal) | **0.63 ms** (fast float32) |
| SVM: C 2¹, γ 2⁻⁷·⁵, clip ±1.5, mix 0.5 | 97.74 ± 0.05 | 95.07 | 86.98 | 93.77 | p = 0.49 / 0.08 / 0.13 | 0.64 ms |

**Summary:**
- **Clean accuracy:** the best SVM (C 2³) is **statistically equal to HGB on clean data.**
- **Robustness:** it is better on heavy noise (p5 +2.1), slightly worse on spikes and held-out noise (−0.5), and equal on everything else.
- **Speed:** it is **about 12× faster per sample** (0.63 vs 7.7 ms, preprocessing included).
- **Room for an ensemble:** SVM and HGB agree on 98.1% of rows, and each is right where the other is wrong about 65 times per seed.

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
