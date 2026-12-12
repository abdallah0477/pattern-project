# Current preprocessing / feature pipeline: critical review against unseen corruption

Scope: local code and docs only (no web sources). All "Source" links are local paths with line numbers. Probe numbers come from three small read-only scripts run with `/home/elhussienawad/HAR/.venv` (they are in the session scratchpad, not the project). Two kinds of probe numbers appear below:
- **"LR A->B"**: an honest cross-device number. `augment(XA)` -> `HARPreprocessor().fit` -> LogisticRegression, scored on device B. Clean = 97.00.
- **"deployed (in-sample)"**: `models/model.pkl` scored on device B. That model was **trained on A+B**, so its clean score is 100.00. Its drops show how sensitive it is to a corruption; they are not accuracy estimates.

## 1. What does the pipeline do exactly (src/preprocess.py, data.py, stress.py, runtime.py, infer.py)?

### Takeaway
Each row goes through these steps: drop 201 hard-coded columns (65–265); split the remaining 360 into 19 contiguous windows (about 20 columns each) and, per row, subtract the window median and divide by max(window std, floor); apply a training-fitted StandardScaler; clip to ±10. Bad cells (NaN/inf) are ignored in the window statistics and then set to 0 (the training mean). The deployed model is a soft vote of three members: SVM (weight 0.2), XGB (0.5) and a noise-trained SVM (0.3). It has two preprocessors that differ only in their fitted constants. Each test file is processed on its own, so no test statistics are pooled.

### Cited Findings
- **Columns.** 65–265 (inclusive) are dropped by default, leaving 360 columns. The offset block is defined as 15–64. — [src/preprocess.py:30-31, 54-55](src/preprocess.py)
- **Windows.** `make_windows` builds contiguous runs of `win=20` kept columns, run separately for columns inside and outside the offset block. A tail shorter than max(5, win//4) is merged into the previous window. — [src/preprocess.py:58-73](src/preprocess.py)
  - Because 65–265 are removed first, "contiguous" means contiguous in the kept-column order. Window 3 therefore joins raw columns **0–14 with 266–270**: tBodyAcc time-domain features with fBodyAcc frequency-domain features.
  - On the deployed preprocessor (19 windows), the windows covering the offset block are 15–34, 35–54 and 55–64; the last has 10 columns. — probe on `models/model.pkl`
- **Per-row standardization.** Each window becomes z = (x − median) / max(std, floor). The floor is `floor_frac`(0.1) × the median training row-spread of that window. Windows with fewer than 3 columns are only centred. — [src/preprocess.py:100-105, 117-137](src/preprocess.py)
  - Deployed floors: 0.03–0.07 for the `mix0.5` preprocessor and 0.42–0.46 on some windows of the noise-1.0 preprocessor. The noise-trained preprocessor therefore damps low-variance rows much more.
- **Scaling and clipping.** A StandardScaler (mean_/scale_ from the training transformed rows) is applied, then a clip to ±10. — [src/preprocess.py:106-109, 150-160](src/preprocess.py)
- **NaN/inf guard.** Rows with any non-finite cell go through the NaN-aware path. A window whose cells are all NaN stays NaN and becomes 0 (the training mean). — [src/preprocess.py:152-159, 121-130](src/preprocess.py)
  - `transform_row` falls back to this batch path whenever the row is not finite. — [src/preprocess.py:162-175](src/preprocess.py)
- **Optional variants, off in deployment.** `win_clip` (per-row MAD winsorizing) and `raw_clip` are both `None`, as the probe of `models/model.pkl` confirms. — [src/preprocess.py:79-88](src/preprocess.py)
- **`augment()` (training only).**
  - For each copy and each row, 1–3 groups get x -> g·x + o, with g log-uniform in [0.67, 1.5] and o ~ U(±2 × the group's median column std).
  - A group is either a (family × gain-type) group from `src/layout.py` or a contiguous run of 15–60 kept columns.
  - Optional Gaussian noise: noise_std × U(0.5, 1.5) per row × the column std. — [src/preprocess.py:187-226](src/preprocess.py)
- **Augmentation recipes.** `base` = augment(noise_std=0.05). `mix0.5` = base plus one extra copy with gain/offset and noise 0.5. The deployed members use `mix0.5` and `noise 1.0`. — [research/t3_models/t3_common.py:5-7, 39-44](research/t3_models/t3_common.py); [models/README.md](models/README.md)
- **Runtime.** `HARModel.predict_row` calls `transform_row` once per preprocessor. It scores RBF-SVMs, with the input clipped to ±2 before the kernel, and an XGB booster. SVM scores get Platt calibration; the weighted probabilities are summed and the argmax is taken. — [src/runtime.py:84-99, 38-53](src/runtime.py)
- **infer.py.**
  - Reads `N.csv` files in numerical order. A row counts as a header when the file has more than one line or a non-numeric first row.
  - If the header contains the names "0".."560", the values are reordered by name.
  - If there are 561 values, they are used as-is. If there are 562 values and no usable header, the **first** value is dropped as an "index column".
  - There is **no per-file try/except**, so one unparsable file aborts the whole run and no `results.txt` is written. — [infer.py:151-175, 184-207](infer.py)
- **Training data range.** Outside 15–64 (and the dropped 65–265), every training cell on both devices lies in [−1, 1], matching UCI-HAR min–max normalisation. Device A's kept maximum is 13.5 because of the +12.5 offset block. There are no NaNs and no duplicate rows. — probe on `load_device('A'/'B')`
- **Brief.** It says each record has "562 continuous numerical features". The training CSV has 562 columns, which is 561 features plus `target`. — [Pattern Recognition Project Fall 2026.pdf p.2](Pattern%20Recognition%20Project%20Fall%202026.pdf); train_data.csv header

### Inferences
- The only invariance built into the preprocessing is to an affine map that is shared by every column of one window and has gain > 0. Everything else relies on augmentation or on the classifier's tolerance.
- The "562 features" wording plus the "drop the first of 562 values" rule is a format risk. If hidden test files have no header and carry a trailing target or placeholder, every feature shifts by one column. The deployed model then scores **20.3%** on device B (probe: `[x[1:], y]` fed to `model.predict`).

### Gaps
- The exact hidden-test CSV format (header or not, 561 or 562 values) is not in the brief. Only the file names and the order are specified.

## 2. What is it provably invariant / robust to, and what breaks it?

### Takeaway
It is exactly invariant (to about 1e-15) to a positive gain plus offset shared by a whole window, and approximately invariant to a global positive gain as long as row stds stay above the floor. It is **not** invariant to anything column-specific, sign-changing, permuting, or affecting part of a window. Several of these corruptions are physically plausible on a new phone: axis-sign conventions, axis swaps, per-column calibration. They cause large drops, especially for the deployed model, which leans heavily on the gravity-angle features.

### Cited Findings (single-row max |Δz| on a device-B row, deployed `mix0.5` preprocessor)
| corruption | max abs change in z |
|---|---|
| window-shared 3x+7 | **1.3e-15** (exact invariance) |
| sign flip of one window | 7.49 |
| +0.5 on one column | 0.98 |
| +0.5 on half a window | 2.06 |
| global 2x+1 on all kept columns | 1.14 (the floor breaks invariance on low-variance rows) |
| global ×1000 | 3.43 |

- One cell set to 1e6 changes 9 z-values by more than 0.5 (max 6.99). The spike inflates that window's std and squashes the other 19 cells toward 0.
- An all-zero row is predicted as class 5 (laying). An all-NaN row is predicted as class 4 (standing). Nothing flags these rows or abstains. — probe

**Accuracy probes (device B).** LR A->B (clean 97.00) / deployed in-sample (clean 100.00).

| corruption | LR A->B | deployed (in-sample) |
|---|---|---|
| per-column offset N(0, 1 sd), fixed across rows | 74.06 | 82.11 (81.05 in an earlier seed) |
| per-column offset 0.5 sd | – | 95.67 |
| per-column gain logN(0, 0.3) | 90.82 | 94.59 / 88.18 (two seeds) |
| sign flip of 60 random kept columns | 47.57 | 40.00 (83.00 with another random set) |
| sign flip of all kept columns | – | 0.58 |
| **flip sign of angle(X, gravity) and angle(Y, gravity) only (cols 558, 559)** | 95.70 | **51.18** |
| **swap x/y (cols 0↔1, angle 558↔559)** | 93.18 | **62.72** |
| permute 40 kept columns | – | 84.38 |
| 60% of cells NaN | 68.99 | 66.85 / 65.69 |
| 90% of cells NaN | – | 28.82 |
| drift across row index, 0 -> 2 col-sd per column | – | 81.83 |
| Cauchy noise 0.1 sd | – | 93.59 |
| 10% of columns zeroed | – | 95.15 |
| 5 cells = 1e6 | – | 95.98 |
| angle columns 555–560 offset 1 sd | – | 90.57 |
| saturation at column p10/p90 | – | 99.42 |
| saturation at |x| > 0.9 | 95.37 | 99.36 |
| quantize to 0.5 sd | – | 98.34 |
| 10% of columns stuck constant | – | 99.14 |
| global ×1000 (unit change) | – | 99.97 |
| linear ramp across columns | – | 99.75 |
| offset +12.5 on one exact window (271–290) | 97.00 | 100 |
| offset +12.5 on misaligned run 281–345 | 95.28 | 99.94 |

**Simulated physical sensor gain**, applied through the UCI [−1, 1] anchor (L-type × g, E-type × g², S-type × g, I-type unchanged; feature types from `src/layout.py`):

| g | LR A->B | deployed |
|---|---|---|
| 0.67 | 95.23 | 98.53 |
| 1.5 | 94.81 | 96.98 |
| 2.0 | 90.24 | 84.36 |

The pipeline's own description of what it handles: "cancels any offset or positive gain shared by a window". — [src/preprocess.py:5-8](src/preprocess.py); [research/T2_decision.md §2.2](research/T2_decision.md)

### Inferences
- **The most dangerous plausible gap is orientation/axis conventions.** A different phone mounting or axis convention flips signs or swaps axes for the S-type features (means, max/min) and the gravity-angle features. The deployed model, with XGB at weight 0.5, loses about 40–50 points when only two angle columns flip sign, while LR barely moves. This suggests the ensemble relies on angle(X/Y, gravity), which matters most for sit/stand/lay. Nothing in augmentation or in the stress tests produces negative gains or swaps (g > 0 always; see section 3).
- **Physical sensor gain is not a window-shared affine map.** Energy features scale with g², I-type features do not scale, and min–max normalisation adds column-specific offsets. Windows also mix families and gain types (see section 6). So the exact-invariance proof covers a synthetic corruption model, not the physical one the brief names ("sensor sensitivity variations"). The probe shows mild degradation at g ≤ 1.5 and a large one at g = 2.
- **Per-column calibration offsets are the next biggest risk.** At 1 column-sd they cost about 23 points (LR, honest number). Augmentation only uses group-shared offsets, so the model has never seen independent per-column offsets.
- **Missing data.** Beyond about 50% missing cells, accuracy degrades steeply (about 66–69% at 60%). There is no imputation better than "training mean", and no use of within-row redundancy, even though the feature families are highly correlated.
- **Spikes leak within a window.** A single extreme cell (1e6) distorts its whole 20-column window because the std is not robust and `win_clip` is off. The model survives 5 such cells (96%) only thanks to the ±10/±2 clips.
- **What is benign:** saturation, quantization, stuck columns, a global unit change and smooth column ramps all cost less than 1.7 points.

### Gaps
- There is no honest (out-of-device) estimate for the deployed ensemble under these probes. The per-fold models were pruned ([models/README.md](models/README.md)), so the deployed numbers are in-sample.
- The probes are single draws (one seed each), so the variance across draws is unknown. The two sign-flip-60 draws gave 40 and 83, which shows the variance is large.
- Duplicated rows and header/format problems are not accuracy issues for per-row inference. The format risks are covered in section 1.

## 3. What do S2–S7 and H1–H3 cover, and what is absent?

### Takeaway
The 13 S-scenarios cover four families:
- positive gain/offset on contiguous column runs or the offset block (S2–S4);
- i.i.d. Gaussian noise with a per-row level (S5);
- sparse ±5–20 sd spikes (S6);
- NaN/inf cells or 20-column NaN windows (S7).

H1–H3 are only noise variants: Laplace, Student-t3, and Gaussian noise on 30% of columns. Sign flips, axis swaps/permutations, per-column independent calibration, physically structured gains (g vs g²), drift, saturation, quantization, dropouts above 3 windows, and format corruption are all absent.

### Cited Findings
- **S2 / S3.** 1–3 contiguous runs of 10–120 kept columns get g ~ logU(0.5, 2). S3 adds an offset ~ U(±6) × the median column std. The same transform is applied to every row. — [src/stress.py:312-319](src/stress.py)
- **S4.** A single positive gain on cols 15–64, which is exactly the offset-block window region the preprocessing is built around. — [src/stress.py:295, 320-321](src/stress.py)
- **S5.** Gaussian noise of lvl × U(0.5, 1.5) per row × column sd, with lvl ∈ {0.1, 0.3, 0.5, 1.0}. — [src/stress.py:322-325](src/stress.py)
- **S6.** A fraction (0.01 or 0.05) of cells get ±U(5, 20) × sd. — [src/stress.py:326-330](src/stress.py)
- **S7.** 1 or 5 NaN cells, or 1 or 3 runs of 20 NaN columns; every 10th row gets one inf. — [src/stress.py:331-341](src/stress.py)
- **H1–H3.** Laplace noise 0.5, Student-t(3) noise 0.5, and Gaussian noise 1.0 on a random 30% of columns, each with a per-row level U(0.5, 1.5). — [research/t3_models/t3_common.py:56-69](research/t3_models/t3_common.py); [research/t3_models/p5_exp.py:5-8](research/t3_models/p5_exp.py)
- **The corruption scale is set from the test device's own column std** (`sd = X[:, KEEP].std(0)`), and the windows in S7 are 20 wide, the same as the preprocessing window. — [src/stress.py:310, 338](src/stress.py)
- **The project flags this limit itself.** "Robustness to shifts unlike our stress families is unknown"; "The stress tests were designed by us". — [research/T2_decision.md §3 'Not done / limits'](research/T2_decision.md)
- **Per-scenario results.**

  | scenario | SVM_REF | deployed soft_platt_Jrob[SVM+XGB+SVMnoise1.0] |
  |---|---|---|
  | S2 | 97.4 | 97.6 |
  | S3 | 96.3 | 96.7 |
  | S4 | 97.9 | 98.0 |
  | S5 0.1 / 0.3 / 0.5 | 96.9 / 94.8 / 92.6 | 97.4 / 95.4 / 93.4 |
  | **S5 1.0** | **86.6** | **87.7** |
  | S6 0.01 | 96.6 | 96.9 |
  | **S6 0.05** | **89.6** | **91.2** |
  | S7 1 cell / 5 cells / 1 window | 97.9 / 97.8 / 96.8 | 98.0 / 97.9 / 97.1 |
  | **S7 3 windows** | **94.2** | **94.9** |
  | H1 / H2 / H3 | 93.1 / 93.8 / 93.7 | 93.9 / 94.4 / 94.6 |

  — [research/t3_models/results/svm_confirm.md](research/t3_models/results/svm_confirm.md); [research/t3_ensemble/results/leaderboard.json](research/t3_ensemble/results/leaderboard.json) (key `confirm3x10::soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0]`)
- **p5 is set by S5 noise 1.0.** "p5 is set by S5 noise 1.0, where every SVM tops out at…"; XGB loses 2.5 p5 points there (about 84 vs 87). — [research/t3_ensemble/results/SUMMARY.md, XGBoost section and item 3](research/t3_ensemble/results/SUMMARY.md)

### Inferences
- **S2–S4 are the same family as the training augmentation:** a positive log-uniform gain on contiguous runs plus an offset scaled by the column std. They only test extrapolation of range (gain 0.5–2 vs 0.67–1.5, offset ±6 vs ±2 sd, run length 10–120 vs 15–60), not new kinds of corruption. S4 targets exactly the block the windows were designed around, so it is near-guaranteed to pass (98.0).
- **The held-out H1–H3 are not out-of-family.** They are additive zero-mean noise like S5, with the same per-row level model. They give no evidence about structural corruptions.
- **Missing families** (with probe evidence from section 2):
  - negative gains / sign flips (40–51%);
  - axis swaps / permutations (63–84%);
  - independent per-column offsets/gains (74–82%);
  - physical gain with E-type g² scaling (84–90% at g = 2);
  - row-ordered drift (82%);
  - missing data above 3 windows / above 50% of cells (29–69%);
  - Cauchy / α-stable noise;
  - saturation at ±1, quantization, stuck/zero columns (mostly benign);
  - corruption of the angle/gravity features specifically;
  - sampling-rate changes (which would move frequency-bin features such as bandsEnergy/maxInds/meanFreq, not affinely);
  - relocation of the class-dependent noise columns;
  - CSV format/column-order changes.
- **The weakest named scenarios** (S5 1.0 at about 87, S6 0.05 at about 90–91, S7 3 windows at about 94–95) are ones the design partly anticipates. The probes suggest the real worst cases lie in families that were never tested.

### Gaps
- Whether the hidden device carries sign/axis-convention or sampling-rate differences is unknown. The brief only lists "calibration offsets and sensor sensitivity variations", "non-stationary noise variance and feature drift", and "outlier detection and robust scaling". — [brief p.3](Pattern%20Recognition%20Project%20Fall%202026.pdf)
- "Feature drift" is named in the brief but has no stress scenario.

## 4. What do the research docs say about robustness and weak spots?

### Takeaway
The docs agree on four points:
- per-row window standardization removes the A/B device signal completely;
- width 20 and the std spread estimator are the most robust choices;
- the deployed ensemble passes the pre-registered ADOPT rule by a thin margin;
- the remaining weak spots are heavy Gaussian noise (S5 1.0), dense spikes (S6 0.05), multi-window dropouts (S7 3 windows), and the sit/stand confusion, which accounts for about 95% of clean errors.

### Cited Findings
- **The real A->B shift is a pure offset.** Constant −12.4968 on cols 15–135 (sd 0.053 across columns), gain ≈ 0.997. After centering, the device-classifier AUC falls from 1.0 to 0.49. — [research/t1_findings.md Summary, 1c-1d](research/t1_findings.md)
- **Naive cross-device accuracy is 16.56/17.29%. P3e reaches HGB 97.84/98.09.** — [research/T2_decision.md §2.2](research/T2_decision.md)
- **Window width (HGB worst-case stress):**

  | width | worst-case stress |
  |---|---|
  | 10 | 61.88 |
  | 20 | 68.73 |
  | 30 | 49.28 |
  | 40 | 18.78 |

  Wider windows collapse. — [research/T2_decision.md §2.3](research/T2_decision.md)
- **MAD/IQR spread estimators** help only on spikes and hurt elsewhere. Clipping inside the window (k = 3/5) raises S6 0.05 (HGB 88.8 -> 93.8; LR 67.4 -> 83.7) but costs noise robustness and clean accuracy. — [research/T2_decision.md §2.4, §2.7](research/T2_decision.md)
- **Naive raw clipping drops to 78.82** (64.54 B->A): "never clip before per-row normalization". — [research/T2_decision.md §2.7](research/T2_decision.md)
- **Training noise 0.05** adds +3.2 to p5 at no clean cost. Noise 0.2 and 0.5 hurt clean accuracy and sitting recall. — [research/T2_decision.md §2.6](research/T2_decision.md)
- **Deployed ensemble:** 97.98 clean, stress mean 95.55, p5 87.94 ± 0.28, held-out 94.28. ADOPT on 3/3 seeds with p5 +1.10 to +1.14 (threshold +1).
  - The doc's own caveats: "the margin over the threshold is small (+0.1 pt); the specialist + Jrob family was picked after seeing the seed-0 screening (selection bias)… hundreds of configurations were screened on the same two folds; the inner-chosen weights are unstable". — [research/t3_ensemble/results/SUMMARY.md item 1](research/t3_ensemble/results/SUMMARY.md); [conclusions_final.md](research/t3_ensemble/results/conclusions_final.md)
- **The chi² kernel SVM** ties the RBF (EQUIV). Settings with γ ≥ 2⁻⁵ "break down under stress (p5 falls to 74, and to 23 at γ = 2⁻⁴)… a few corrupted cells dominate the distance". — [research/t3_ensemble/results/conclusions_chi2.md](research/t3_ensemble/results/conclusions_chi2.md)
- **Sit↔Stand is about all of the error** (173 + 184 of 375 errors for the winner). — [SUMMARY.md item 7](research/t3_ensemble/results/SUMMARY.md)
- **T1 caveat.** Row statistics over the mixed-variance block add about 0.17 of noise to low-variance columns (std as low as 0.064). — [research/t1_findings.md 1d](research/t1_findings.md)
- **E9.** The two fold models lean on different windows (dropping cols 551–560 costs 22.4 for A->B vs 0.25 for B->A). — [research/T2_decision.md §3](research/T2_decision.md)

### Inferences
- E9 together with the angle-flip probe (51%) means the final model's dependence on window 18 (cols 551–560: the gravity angles plus fBodyGyroJerkMag) is a single point of failure. The research docs flagged it ("Worth checking that the final A+B model is not dominated by one window") but did not resolve it.

### Gaps
- No doc reports per-window or per-family ablation of the **final A+B** model.

## 5. Leakage / overfitting risks in the protocol

### Takeaway
There is no direct data leakage: grouped inner CV, structural asserts, and shuffled-label checks all pass. There are, however, real **selection-overfitting** risks:
- the same corruption generator (S2–S7) is used for the inner selection objective, for the outer stress score, and (in shape) for the training augmentation;
- the "held-out" H set enters the ADOPT decision rule;
- about 300 configurations were screened on the same two folds with only 2 devices;
- the outer clean cross-device score is almost an in-distribution estimate, because the only real A/B shift is exactly the one the preprocessing cancels.

### Cited Findings
- **Inner objective.** J = 0.5·clean OOF + 0.5·mean stressed OOF over the 13 scenarios (stress seed 50+fold). `Jrob` = 0.5 clean + 0.25 stress + 0.25 × **S5-noise-1.0**. Calibrators and stackers are fitted on clean plus stressed OOF rows. — [SUMMARY.md Protocol; "Decisions made without the user"](research/t3_ensemble/results/SUMMARY.md)
- **Outer reporting** uses the same 13 scenarios with different seeds. H1–H3 are "never used for training or selection". However, the rule adds "ADOPT only if held-out noise ≥ ref − 0.3". — [SUMMARY.md Protocol / Decision rule](research/t3_ensemble/results/SUMMARY.md)
- **Multiple comparisons, stated by the project itself.** "~300 configurations were screened on the same two outer folds… which families went to confirmation was decided after seeing screening results." — [SUMMARY.md Protocol](research/t3_ensemble/results/SUMMARY.md)
- **The noise specialist matches the stress families.** It is trained with Gaussian noise 1.0, which matches S5 1.0 and H3 1.0. The `mix0.5` copy matches S5 0.5. — [t3_common.py:5-7, 39-44](research/t3_models/t3_common.py)
- **Leak check.** No row is shared across the inner split; shuffled labels give 15.2–17.4% (chance); an ungrouped 5-fold over augmented rows would inflate to 98.95%. — [SUMMARY.md Leakage self-check](research/t3_ensemble/results/SUMMARY.md)
- **Constants derived from the two training devices.** The noisy range 65–265 and the offset block 15–64 / 15–135 come from A-vs-B analysis, which is training data only. — [T2_decision.md §2.1-2.2](research/T2_decision.md); [t1_findings.md](research/t1_findings.md)
- **The deployed models have "no test accuracy of their own".** — [models/README.md](models/README.md)

### Inferences
- **The stress metrics measure robustness to the project's own corruption generator, and selection optimised for it.** The inner J uses the same scenario definitions (different seeds) as the outer stress mean/p5, so stress mean/p5 are optimistically biased as estimates of robustness to unseen corruption types.
- **The H set is only partly held out.** It is used as an ADOPT gate, and its families (Gaussian at 1.0; Laplace and t3, which are close cousins) were effectively targeted by the noise specialist.
- **The effective sample size for "unseen device" is 2 folds.** The only real device shift (a constant offset) is cancelled exactly by construction (AUC 0.49 after centering), so the roughly 98% clean LODO accuracy says little about a device with a different kind of shift.
- **With about 300 configurations and ADOPT margins of +0.1 point over the threshold**, the ensemble's advantage over SVM_REF is within plausible selection noise. The project acknowledges this.
- **A further, subtler risk.** The window boundary at 15/65 is fitted to where device A's offset lives. For a hidden device it is only an arbitrary partition. That is benign for window-aligned shifts but gives no special protection elsewhere: misaligned +12.5 offsets cost only about 1.7 points (LR 95.28), thanks to augmentation.

### Gaps
- No leave-one-corruption-family-out evaluation exists (for example, select on S2–S5 and evaluate on S6/S7/H). That would quantify the generator-overfitting bias.

## 6. Feature semantics of the 561 features and whether windows respect block boundaries

### Takeaway
Under the UCI-HAR layout hypothesis (`src/layout.py`), the windows are **not** aligned to feature families, domains, or gain types:
- window 3 joins time-domain tBodyAcc (0–14) with frequency-domain fBodyAcc (266–270);
- window 1 crosses tBodyAcc -> tGravityAcc at col 40;
- the frequency windows straddle fBodyAcc/fBodyAccJerk/fBodyGyro/magnitude boundaries;
- the last window mixes fBodyGyroJerkMag with the 7 angle features.

Dropping 65–265 also removes, under that layout, most of tGravityAcc and all of tBodyAccJerk, tBodyGyro, tBodyGyroJerk and the five t*Mag families.

### Cited Findings
- **Layout used (hypothesis, "checked indirectly").** Time blocks of 40 features (tBodyAcc, tGravityAcc, tBodyAccJerk, tBodyGyro, tBodyGyroJerk), then 5 time-magnitude blocks of 13, then 3 frequency blocks of 79, 4 frequency-magnitude blocks of 13, and 7 angle features.
  - Each feature carries a gain type: L (linear), E (energy, g²), S (signed), I (invariant).
  - "The preprocessing itself does not depend on it." — [src/layout.py:1-9, 24-110](src/layout.py)
- **Deployed window -> family map** (probe of `models/model.pkl` windows vs `FAMID`):

  | window | columns | families |
  |---|---|---|
  | w0 | 15–34 | tBodyAcc |
  | w1 | 35–54 | tBodyAcc + tGravityAcc |
  | w2 | 55–64 | tGravityAcc |
  | **w3** | **0–14 + 266–270** | **tBodyAcc + fBodyAcc** |
  | w4–6 | – | fBodyAcc |
  | w7 | – | fBodyAcc + fBodyAccJerk |
  | w11 | – | fBodyAccJerk + fBodyGyro |
  | w15 | – | fBodyAccMag + fBodyGyro |
  | w16 | – | fBodyAccJerkMag + fBodyAccMag + fBodyGyroMag |
  | w17 | – | fBodyGyroJerkMag + fBodyGyroMag |
  | w18 | 551–560 | fBodyGyroJerkMag + angle |

- **`research/feature_blocks.csv` is not a family map.** It holds correlation-cluster ids (cut |r| ≥ 0.5) from T1. The largest cluster has 224 columns and the size-weighted family purity is 0.354, so it was "not usable as gain groups". — [research/t1_analysis.py:227](research/t1_analysis.py); [research/t2_gain/t2_gain_findings.md:14, 44](research/t2_gain/t2_gain_findings.md)
- **Family-type groups are used only in augmentation, not in windowing.** — [src/layout.py:112-127](src/layout.py); [src/preprocess.py:201](src/preprocess.py)
- **The offset block is not a correlation or family block.** "It is a device-shift block, not a feature-family block." — [research/t1_findings.md Summary](research/t1_findings.md)

### Inferences
- **A window mixes statistics with different physical responses** (means, stds, energies, entropies, arCoeffs, correlations, and time and frequency domains). A real per-sensor effect therefore never acts as a "window-shared affine map", which is the only exact invariance.
  - Sensor gain multiplies L features by g, E by g², and leaves I unchanged.
  - An accelerometer bias moves tBodyAcc/tGravityAcc means but not frequency features.
  - Aligning windows to (family × gain type), or to sensor (acc vs gyro) and domain, would make the invariance match physical corruptions more closely. Whether that helps is untested here.
- **Window 3 (0–14 with 266–270) is an artefact of dropping 65–265 before windowing.** A bias on tBodyAcc-mean (cols 0–2) is not shared with fBodyAcc and enters the z-values of the whole window. The probe showed a small effect for +0.5 (LR 96.98 vs 97.00), so the practical impact may be minor.
- **Hard-coded column indices.** If the hidden device places its class-dependent noise or its offset elsewhere, nothing detects it. A probe that relocated class-dependent noise onto cols 300–350 dropped LR to 89.13. The deployed ensemble was resilient (99.64 in-sample), probably thanks to the input clip ±2 and the trees.

### Gaps
- The UCI-layout mapping is only an indirect hypothesis on this data (per [src/layout.py:3-5](src/layout.py)), so the family-boundary statements above are conditional on it.
- Whether the hidden test set keeps the injected-noise columns at 65–265 is unknown, and the project explicitly decided not to rely on it. — [T2_decision.md §3](research/T2_decision.md)
