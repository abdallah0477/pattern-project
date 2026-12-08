# Local project facts constraining unsupervised denoising of columns 65–265

Scope: this note covers only what is in the project directory `/home/abdallah-elmahdy/Desktop/Fall27/Pattern/Project`. No web sources were used. Paths are relative to that directory, and line numbers are given as `file:Lx`.

Tags:
- **[V-read]**: I read it in the file cited.
- **[V-ran]**: I computed it myself in this session with `/tmp/claude-1000/s/204923732166/scratchpad/check.py` and `/tmp/claude-1000/s/204923732166/scratchpad/check2.py`. These are read-only scripts. They took 4.5 s, and their only preprocessing was the T2 offset fix: per row, subtract the median of columns 15–64 from columns 15–135.
- **[Inference]**: my own reasoning, not a measurement.

Numbers from earlier T2 work are quoted from the project files, which mark them as "agent" or "verified" (`tests.md:L7-L10`).

---

## Q1. What the brief says (noise, grading, latency, single-row input, rules)

### Takeaway
The brief asks the preprocessing to "account for" **"Non-stationary noise variance and feature drift"**. It does not say how, and it places no restriction on techniques. Grading is 70% leaderboard performance on a held-out test set, combining accuracy (dominant) with per-sample running time. Each test sample arrives as its own CSV, and each one must be timed separately, preprocessing included.

### Cited Findings
- The system must "handle real-world variations and multi-device sensor heterogeneity". The preprocessing module "should account for":
  - "Hardware calibration offsets and sensor sensitivity variations…";
  - "**Non-stationary noise variance and feature drift**";
  - "Outlier detection and robust scaling".

  [V-read] — `Pattern Recognition Project Fall 2026.pdf`, p.3, §2.1 System Specs
- Required modules: preprocessing and feature normalization, feature selection or dimensionality reduction, model selection with CV, and error analysis [V-read] — PDF p.3 §2.1
- Objective 3 is a pipeline "capable of generalizing to **unseen hardware environments**" [V-read] — PDF p.2 §1. The test set is "Held-out unseen evaluation data (\data) used for final leaderboard ranking" [V-read] — PDF p.4 §2.2. The brief never literally says "hidden device". That the test set is a new device is an inference from Objective 3 and §2.1.
- Records have "**562 continuous numerical features**" [V-read] — PDF p.2. The training CSV actually has 561 feature columns (`0`–`560`) plus a `target` column [V-ran: CSV header]. `src/preprocess.py:L29` uses `N_FEATURES = 561`.
- Grading [V-read] — PDF p.6 §7:
  - Report and discussion: 30%.
  - **Project Performance: 70%**, on the hidden test set. "Both the Classification Accuracy and Running Time are factored into the final leaderboard ranking."
- FAQ 5: "Accuracy carries the dominant weight". Example: "92.0% accuracy with a 5-second runtime will rank above … 80.0% accuracy with a 2-second runtime" [V-read] — PDF p.6 §8.
- FAQ 2: "entirely free to use any machine learning or pattern recognition approach… discover the optimal combination of preprocessing, feature engineering, and classification models". Deep models are allowed, with a limit of "**2 billion parameters** running concurrently" [V-read] — PDF p.6. **No rule forbids or requires dropping columns, and none forbids unsupervised preprocessing.**
- Input format: `infer.py` receives a folder `data` with **N individual CSV files** `1.csv … N.csv`, which must be processed in strictly increasing numerical order [V-read] — PDF p.7 §9.1.
- Timing: `time.txt` holds "the elapsed execution time (in seconds) for each test iteration (including preprocessing and inference)". The timer starts "immediately after loading the test CSV file" and stops after the prediction, with disk I/O excluded. Times are rounded to 3 decimals [V-read] — PDF p.8 §9.2.2. Its example values are 0.038–0.051 s per sample (PDF p.8).
- The project treats each test CSV as one sample processed alone: "each test CSV is processed on its own; no statistics are pooled across test files" [V-read] — `research/T2_decision.md:L33`.

### Inferences
- "Account for non-stationary noise variance" can be read either as "remove/neutralize" (dropping qualifies) or as "model/denoise". The brief does not choose. The team's earlier reading was that it is a challenge to *handle*, not a feature to exploit (`tests.md:L69`).
- The brief does not forbid using all test files together (transductive use). However, files are timed one per iteration, and the project's own rule is per-row only (`T2_decision.md:L33`). Any denoiser that needs batch statistics from test rows would break that rule and is untested.
- Because time is measured per sample and rounded to 1 ms, a denoiser costing a few hundred microseconds is invisible at that resolution. Accuracy dominates the ranking.

### Gaps
- The exact ranking formula (how accuracy and time are combined) is not given in the PDF.
- The PDF does not say whether the hidden test data contain the same injected noise in 65–265, or any noise at all. The project records this as unknown (`research/T2_decision.md:L158`).
- I did not verify that each test CSV holds exactly one row. "N individual CSV files representing test samples" strongly suggests it.

---

## Q2. What the injected noise is, and what the clean signal under it looks like

### Takeaway
The noise covers exactly columns 65–265 on both devices. In every cell it is independent, zero-mean Gaussian noise on an **absolute scale** (the same in every column), and its std is **fixed per class** and linear in the class id: σ ≈ 0.15, 1.1, 2.06, 3.0, 4.0, 4.97. Pooled noise variance is about 9.8–9.95, while the natural variance per column is only about 0.03–0.09. SNR is therefore about 0.01, and above 1 only for walking rows. Under the noise lie the UCI-HAR tGravityAcc arCoeff/correlation, tBodyAccJerk, tBodyGyro, tBodyGyroJerk and the five time-domain *Mag* families, plus fBodyAcc-mean-X.

### Cited Findings
- **Location.** The noisy set is exactly columns 65–265 (201 contiguous columns) on both A and B.
  - Per-column ladder slope: 0.842–1.088 (A) and 0.862–1.127 (B) inside the block, and ≤ 0.0203 (absolute) everywhere else [V-read] — `research/t2_noise/t2_noise_findings.md:L9`.
  - The edges are sharp. The class-5 minus class-0 variance excess is 0.02 at column 64, 24.0 at 65, 22.24 at 265 and −0.03 at 266 [V-read] — `research/T2_decision.md:L42`, `tests.md:L79`.
  - Stability: Nogueira Φ = 1.000 over 100 bootstraps [V-read] — `T2_decision.md:L43`.
- **σ per class** (walk/up/down/sit/stand/lay) [V-read] — `t2_noise_findings.md:L11-L12, L34-L35`:
  - A: 0.149, 1.102, 2.059, 3.011, 4.006, 4.986;
  - B: 0.149, 1.098, 2.066, 2.989, 3.970, 4.945;
  - linear fit σ_k ≈ 0.134 + 0.967·k (A).
  - Walking is not noise-free (`t2_noise_findings.md:L42`).
- **Gaussian, not uniform.** Excess kurtosis is about 0 in every class (−0.055 to 0.122), and |skewness| ≤ 0.041. By contrast, clean columns are heavy-tailed, with median kurtosis 32.8 (A) / 56.6 (B) [V-read] — `t2_noise_findings.md:L38-L41`.
- **σ is fixed per class, not drawn per row.** Within a class, the sd of the per-row σ̂ matches the χ(13) sampling sd (ratio 0.97–1.07) [V-read] — `t2_noise_findings.md:L43`.
- **Independent across cells.** The mean |r| among the 13 duplicate-difference columns is 0.026–0.035, against an independence null of about 0.030–0.032 [V-read] — `t2_noise_findings.md:L44`.
- **Absolute, not scaled to the column.**
  - The CV of σ across the 13 pairs (0.018–0.030) equals the sampling CV (`L45`).
  - The CV across columns of the excess variance is 0.055, which also equals the sampling CV.
  - The noise variance is uncorrelated with the column's natural sd (r = −0.028 / −0.057), although natural sd ranges from 0.02 to 0.60 (`t2_noise_findings.md:L65-L69`).
- **Zero-mean.**
  - Duplicate-pair difference means are within SE (`L36-L37`).
  - Against clean affine partners, any mean shift is ≤ about 0.15, which is ≤ 3% of σ_k. Conclusion: "class means are not shifted, only variances" [V-read] — `t2_noise_findings.md:L73-L78`.
- **Not tied to row order.** corr(σ̂, row index) = 0.007 / 0.000, while corr(σ̂, label) = 0.938 / 0.937 [V-read] — `t2_noise_findings.md:L46`.
- **Duplicated columns.** Columns 200–212 are exactly equal to 213–225 in the clean signal (tBodyAccMag == tGravityAccMag in UCI-HAR). Their difference /√2 is therefore pure noise, and the noise was measured from it [V-read] — `t2_noise_findings.md:L13, L28-L30`. Sanity check: the clean exact pair 16 vs 281 has a difference sd of 0.0041 (A) / 0.0080 (B) (`L30`).
- **SNR** [V-read] — `t2_noise_findings.md:L80-L87`:
  - Pooled noise variance: 9.950 (A) / 9.778 (B).
  - Natural variance of the noisy columns: median 0.0912 / 0.0934.
  - SNR: median 0.0092 / 0.0095, max 0.0553 / 0.0547.
  - Median SNR per class: A [4.094, 0.075, 0.021, 0.010, 0.006, 0.004]. For non-walking classes the noise is 13–250× the natural variance.
- **Correlations.**
  - At the class-5 noise level, a noisy column's max |r| with any column is 0.123 (A) / 0.115 (B) (median), versus 0.982 for clean columns.
  - In class 0 (low noise) the noisy columns' max |r| is 0.600 / 0.617, versus a clean-column median of 0.963.

  [V-read] — `t2_noise_findings.md:L58-L59`
- **Feature names under the noise** [V-ran]. These come from `src/layout.FEATURE_NAMES`, which the file itself calls "a hypothesis taken from the public UCI-HAR 561-feature layout… checked indirectly" (`src/layout.py:L1-L5`):

  | Family | Columns | Count | Notes |
  |---|---|---|---|
  | tGravityAcc | 65–79 | 15 | arCoeff 0–11 + correlation |
  | tBodyAccJerk | 80–119 | 40 | |
  | tBodyGyro | 120–159 | 40 | |
  | tBodyGyroJerk | 160–199 | 40 | |
  | tBodyAccMag | 200–212 | 13 | |
  | tGravityAccMag | 213–225 | 13 | |
  | tBodyAccJerkMag | 226–238 | 13 | |
  | tBodyGyroMag | 239–251 | 13 | |
  | tBodyGyroJerkMag | 252–264 | 13 | |
  | fBodyAcc-mean0 | 265 | 1 | |

  Column 64 is tGravityAcc-entropy2 and column 266 is fBodyAcc-mean1. The earlier note says the naming is partly unverified; the verified parts are the 200–212 == 213–225 duplication and the 16 ≡ 281 duplicate [V-read] — `t2_noise_findings.md:L89-L92`.
- **Overlap with the offset block.** The block 15–135 carries a −12.5 additive offset on Device A, so columns 65–135 are both offset and noisy. The offset fix must use the median of 15–64 only [V-read] — `T2_decision.md:L53`, `t2_noise_findings.md:L213`.
- **How redundant the clean signal is with the kept 360 columns:**
  - Clean-partner check: only 36 (A) / 37 (B) noisy columns have an exact affine clean partner, defined as class-0 residual sd ≤ 1.05·σ0 [V-read] — `t2_noise_findings.md:L74`.
  - [V-ran] A ridge from the 360 clean columns to the 201 noisy columns, **fitted on walking rows only** and tested cross-device on walking rows, explains a median of **47% (A→B) / 50% (B→A)** of the within-class natural variance of the noisy columns.
  - [V-ran] A ridge fitted on all rows predicts the per-class **column means** of the noisy block on the other device with median R² 0.52–0.63, depending on α (10 to 10⁴). The 10th percentile is negative.
  - Caveat on the R² ceiling: the measured class means carry sampling error. The median SE² is 0.0115, against a median between-class variance of 0.032–0.037, so the ceiling is about 0.7 [Inference from those two numbers].
- **Rank structure of the natural signal** [V-ran]:
  - In walking rows (σ0² = 0.022, subtracted from the diagonal), the natural covariance of the 201 columns has top eigenvalues 1.88, 0.60, 0.52, 0.42… (A) and 2.16, 0.58, 0.52… (B).
  - Its participation ratio is 15.6 (A) / 14.0 (B), and the top 10 components hold 57–58% of the positive variance.
  - So in walking rows the natural signal is moderately low-rank: about one dominant direction plus a tail.

### Inferences
- The noise model is fully known and simple: independent per cell, Gaussian, identical in every column, with one variance per row. That is the textbook setting for linear-Gaussian (Wiener/PCA) or shrinkage denoising. **But** the per-row variance *is* the label, so any denoiser that estimates or adapts to that variance becomes a label reader (see Q4).
- Natural information in 65–265 is recoverable only for walking rows, and about half of that within-class variance is already linearly predictable from the 360 clean columns. Static-class rows (SNR ≤ 0.022) have essentially nothing to recover per row.
- Because the noise is independent across cells, **off-diagonal covariances of the block are noise-free**. A label-free estimate of the natural covariance is therefore Σ_total − σ̄²·I, with σ̄² estimated label-free from the 13 duplicate pairs. This is how the eigen-analysis in Q3 was done.

### Gaps
- I did not compute the share of natural information in 65–265 that is *class-discriminative* and not already in the clean columns. The closest evidence is the c1 result in Q3: +0.08 to +0.59 points over dropping, with no significance test.
- The UCI-HAR names for the columns have not been checked against an actual `features.txt`.

---

## Q3. Denoise/rebuild alternatives already tried, and their numbers

### Takeaway
Ten variants were tested in T2 (`t2_noise_analysis.py`), several of them already **label-free (unsupervised)**: ridge rebuild, constant-weight Wiener, PCA above a noise null, aggregates, and up-noising. None beat dropping by more than +0.59 points, and none was significance-tested. Only methods that read the per-row noise *magnitude* scored higher, and those fail the leak tests. PCA found **only one component** above the pure-noise null.

### Cited Findings
- **Setup** [V-read] — `t2_noise_findings.md:L98-L121`:
  - Offset fix per row from the median of columns 15–64.
  - All transforms are per row, with constants fitted on the training device.
  - σ̂ is "the row's own **label-free** noise estimate from the 13 duplicate pairs".
  - Models: StandardScaler + LR (C=1), and RBF-SVM (C=10, gamma='scale').
  - Validation: leave-one-device-out, A→B and B→A.
- **Leak tests (L1/L2)** [V-read] — `t2_noise_findings.md:L118-L121`. Test labels are used only to decide how much extra noise to add.
  - **L1** (5 derangements): each test row gets extra noise up to a wrong class's σ, when that is higher. On average 45.6% of rows change.
  - **L2**: every row is raised to the class-5 level (80.5% of rows change).
- **Results**, accuracy %, A→B / B→A [V-read] — `t2_noise_findings.md:L125-L170`; `research/t2_noise/t2_method_results.csv`:

  | Method | Labels used? | LR clean | SVM clean | Leak (dL2 LR; SVM) |
  |---|---|---|---|---|
  | a_drop | — | 96.89 / 96.59 | 96.64 / 96.98 | 0.00 |
  | b_keep | — | 94.34 / 93.01 | **98.78 / 98.92** | LR −3.08 / −2.80; SVM **−42.69 / −43.26** (L2 → 56.09 / 55.66) |
  | c1_regfill (ridge α=10, clean → noisy; noisy cells never read at test time) | no | 97.03 / 96.67 | 97.23 / 97.11 | 0.00 |
  | c2_wiener_const (P + w_j(x−P), constant w_j = r_j/(r_j + pooled noise var)) | no | 97.06 / 95.92 | 97.23 / 96.98 | LR −0.61 / −0.80; SVM −0.08 / −0.22 |
  | c3_wiener_row (per-row w = r_j/(r_j + σ̂_i²)) | no | 96.59 / 95.87 | 97.23 / 97.17 | SVM L1 −0.49 / −0.67, L2 −0.47 / −0.78 |
  | c4_pca_lowrank (PCA scores above the pure-noise null) | no | 96.92 / 96.61 | 96.59 / 96.98 | \|dL\| ≤ 0.08 |
  | d_rescale ((x − median)/σ̂_i) | no | 94.98 / 94.31 | 95.12 / 95.01 | L1 LR −4.18 / −3.72; SVM −6.48 / −5.32 |
  | e_aggregates (13 pair means + 10 family means) | no | 96.50 / 96.56 | 96.78 / 97.06 | LR −0.78 / −0.28; SVM −1.64 / −1.66 |
  | f_equalize_train | no | 95.76 / 95.31 | 94.87 / 95.39 | LR −0.94 / −1.17 |
  | f_equalize_both (stochastic up-noise on test too) | no | 94.15 / 93.42 | 94.59 / 94.45 | \|dL\| ≤ 0.53 |
  | g_sigma_only (log σ̂ alone) | no | 73.43 / 71.89 | 73.73 / 74.45 | L2 → 18.83 / 18.31 |

  The c4 eigenvalues were [23.74, 16.85, 16.26, 16.22, 16.0] against a null of 18.43 (A), and [23.73, 16.95, …] against 17.88 (B). "Only 1 component survives" (`L109`).
- **Written conclusions in the project:**
  - "The noisy block cannot be usefully denoised: SNR is ≤ 0.022 for 4 of 6 classes and only 1 PCA component is above the noise null. The keep-as-is SVM's 98.8–98.9 is not reachable without the leak." [V-read] — `t2_noise_findings.md:L215`
  - For LR, c1 is still a linear function of the clean columns, so its gain "can only come from changed effective regularization" [Inference in source] — `L187`.
  - "Differences of ≤ 0.1 point between methods are not meaningful", because LR is sensitive to the BLAS thread count (`L217`).
- **Final decision.** Drop columns 65–265. Rebuilding gave "+0.1 to +0.6 over dropping; not significance-tested and not worth the complexity" [V-read] — `T2_decision.md:L14, L39-L50`; `tests.md:L87-L99`.
- **Was a purely unsupervised method tried?** Yes, as defined here: c1, c2, c3, c4, d, e and f all fit their constants without labels. c4 (PCA with a simulated noise null) and c2 (constant Wiener shrinkage) are the textbook unsupervised denoisers. c3 and d use the per-row σ̂, which is label-free but leaks [V-read] — `t2_noise_findings.md:L100-L114`.
  - Not tried, per the tables in `t2_noise_findings.md` and `tests.md`: nonlinear unsupervised denoisers (denoising autoencoders, kernel PCA, dictionary/sparse coding, robust PCA, matrix completion, factor analysis with a fixed noise variance) and per-column shrinkage in a different basis. **I found no record of any of these in the files read.**
- **My own checks of linear-unsupervised capacity** [V-ran]:
  - Label-free natural covariance Σ_total − σ̄²I, with σ̄² = 9.951 (A) / 9.780 (B) from the duplicate pairs:
    - top eigenvalues 13.79, 6.90, 6.31… (A) and 13.95, 7.17, 6.76… (B);
    - pure-noise null top eigenvalue 8.48 (A) / 8.11 (B);
    - **1 component above the null on each device**, which reproduces c4.
  - The trace of the estimate is −33.0 (A) / +3.8 (B), meaning the total natural variance is smaller than the sampling error of the noise variance.
  - The pooled column variance is about 9.77, essentially equal to the noise variance.
  - Ridge from clean → noisy fitted on **all** rows (α=10, the c1 setting): on the other device's walking rows the residual exceeds the natural variance (median 0.31 vs 0.036). The ridge coefficients mostly fit noise (360 predictors, target noise variance about 10, n about 3600). Only at α = 10⁴ does it explain a positive share (8–12%).

### Inferences
- The project has largely tested the linear-unsupervised space already. The Gaussian, isotropic, known-variance setting is exactly where PCA/Wiener is near-optimal for linear methods, and it gives one usable component.
- Nonlinear unsupervised denoisers face the same information limit: SNR about 0.004–0.02 for non-walking rows. Nonlinearity cannot create information that the cell values do not contain. It could exploit the signal's low-rank or manifold structure *together with the clean columns*, but then it mostly re-expresses the clean columns, which is what c1 already does.
- c1's per-column predictions with α=10 contain a large noise-fit component (see above). Larger α, or regression only onto the one significant component, might be a cleaner version of the same idea. This is untested for accuracy.

### Gaps
- No significance test (McNemar or seeds) was run for c1 vs drop on the T3 final model (HGB). All c1–c4 numbers are for LR and SVM, not for the adopted HGB pipeline with window standardization and augmentation.
- No denoiser was evaluated under the T3 stress suite (S2–S7) or the held-out noise types H1–H3 (`tests.md:L306-L342`).

---

## Q4. The leak mechanism and what it implies for any denoiser

### Takeaway
Per-row noise magnitude predicts the class at 98% (A→B). Any denoiser whose *output* depends on, or still carries, the row's noise level re-imports the label. That includes adaptive shrinkage, per-row normalization and any nonlinear model of the residual. Even a **fixed** linear denoiser leaks through the energy of its residual noise, and the leak grows with the number of components kept.

### Cited Findings
- The per-row std over columns 136–265 by class is 0.44, 1.18, 2.07, 3.04, 3.97, 4.89 (A). As the only feature, A→B, it gives **98.03%**. corr(noise, label) = 0.992; corr(noise, row index) = 0.009 [V-read] — `tests.md:L61-L66`; `T2_decision.md:L41`.
- The 13-pair σ̂ alone gives 73.4% (only 13 degrees of freedom), and it collapses to 18–19% under L2 [V-read] — `t2_noise_findings.md:L175`.
- Leak channels the project identified [V-read]:
  - row std of the noisy block, σ̂, division by σ̂, per-row Wiener weights (`t2_noise_findings.md:L214`);
  - "Row-wise std normalization over a block that includes 65-135 leaks the same way" (`L214`);
  - d_rescale: "The natural part divided by sigma_hat carries 1/sigma, which is the class" (`L181`);
  - c3: "Per-row shrinkage weights depend on sigma_hat, so they encode the class" (`L182`);
  - e_aggregates: "still carry the noise magnitude" (`L179`);
  - RBF-SVM reads variance nonlinearly, but "LR cannot read variance linearly" (`L174`).
- Earlier T1 suspicion: the +3 points of a median/std normalization over 15–135 came from injecting 1/(noise scale) into columns 15–64 [V-read] — `research/T1_decisions.md:L32`.
- Policy: "Never use per-row noise-scale features" (`t2_noise_findings.md:L214`). "A model that relies on it is a bet on the test generator, not on human movement" (`T1_decisions.md:L40`). Rationale: "If the hidden set has it, using it gains at most about 2 points; if it doesn't, the loss could be tens of points" (`tests.md:L69`).
- Device classifiers cannot detect this leak, because the noise is identical on both devices (`T1_decisions.md:L34`).
- **New check: residual leak of a fixed unsupervised linear denoiser** [V-ran].
  - Setup: project the block onto the top-q label-free natural PCs, with constant Wiener gains w/(w + σ̄²) (first gain 0.58).
  - Then train LR on the **log row-energy of the denoised output alone**, cross-device.

  | q | A→B | B→A |
  |---|---|---|
  | 1 | 19.97% | 18.40% |
  | 3 | 29.26% | 30.44% |
  | 10 | 40.72% | 41.70% |
  | 50 | 60.72% | 61.88% |

  Chance is about 19.5% (`tests.md:L192`).

### Inferences
- A "leak-free" denoiser output must not be a statistic whose distribution depends on σ_row. Strictly, only methods that **never read the noisy cells** are leak-free: drop, and c1 at test time. Any function of the noisy cells passes along a noise part whose variance scales with σ_k². A nonlinear classifier (RBF, trees, MLP) can read that variance, as the q = 50 result shows (about 61% from one energy number).
- Projection onto 1 component nearly removes the channel (about chance), but that component is exactly the one that adds nothing over dropping (c4).
- The textbook unsupervised denoisers (adaptive Wiener, SURE/James–Stein shrinkage, noise-level-aware autoencoders, robust PCA with per-row sparsity) estimate the noise level per sample. That is by construction the leak channel the project forbids.
- Robustness argument: if the hidden set has a different noise-to-class mapping, or no noise, a denoiser trained on class-dependent noise sees a different input distribution. L1/L2 (`t2_noise_findings.md:L118-L121`) are the project's prepared stress tests for this, and any candidate that reads 65–265 is meant to be run through them (`L216`).

### Gaps
- I did not test whether a tree model (the adopted HGB) picks up residual-energy leaks from a low-q denoiser. My check used a single LR feature, which is a lower bound on what a flexible model can extract [Inference].

---

## Q5. Practical constraints (single-row arrival, latency, current pipeline, data size)

### Takeaway
Rows are processed one at a time, using only training constants. The current pipeline drops 65–265 and costs about 0.4 ms to transform plus about 1.5–7 ms for the HGB predict. About 3600 labelled rows per device are available, and only two devices, which share the same noise.

### Cited Findings
- Training sizes: A has 3604 rows, B has 3605; 561 features; 6 classes [V-read] — `tests.md:L5`.
  - Class counts A: [598, 524, 510, 623, 696, 653]; B: [597, 565, 508, 618, 614, 703] [V-ran].
- Current pipeline (`HARPreprocessor`, defaults `noisy=(65, 265)`) [V-read] — `T2_decision.md:L12-L31`; `src/preprocess.py:L1-L23, L29-L31, L54-L55`:
  - (1) drop 65–265;
  - (2) per-row median/std within windows of 20 kept columns, not crossing the 15–64 offset-block boundary, with a std floor of 0.1 × the median training row-std;
  - (3) StandardScaler, then clip ±10;
  - (4) NaN/inf guard;
  - (5) training-only augmentation;
  - (6) all 360 kept features.

  It has a single-row path, `transform_row`. `augment()` also adds noise only on kept columns (`src/preprocess.py`, `augment`: `Z[:, keep] += …`).
- Latency per row, A→B models [V-read] — `T2_decision.md:L119-L129`:
  - `read_sample`: 19,625 µs (outside the timer);
  - `transform_row`: 375 µs;
  - LR as numpy argmax: 3 µs;
  - HGB 1-thread: 5,310 µs.
- T3 finalists' latency: 1,531–7,068 µs [V-read] — `tests.md:L278-L285`.
- Per-sample cost of the T2 denoisers [V-read] — `t2_noise_findings.md:L191-L208`:
  - c1 roughly doubles LR cost: 968 vs 461 µs median;
  - c4 PCA: 512 µs (LR) and 2,022 µs (SVM);
  - c1 could be folded into one affine map for LR [inference in source].
- T3 status:
  - adopted HGB ("robust": depth 4, `max_features=0.3`, 250 trees) at about 98.00 ± 0.13 clean, stress p5 78.47 (`tests.md:L291-L296`);
  - with "mix, noise 0.5" augmentation: clean 97.96, p5 84.70 (`tests.md:L326-L333`).

  For reference, drop plus LR/SVM gives 96.6–97.0 (Q3).
- Decision rule for adopting any change, fixed in advance [V-read] — `T2_decision.md:L137-L140`:
  - clean accuracy within 0.3 points, or McNemar p ≥ 0.05;
  - stress mean not lower;
  - stress p5 up by at least 1 point.

### Inferences
- A per-row linear denoiser (a projection of 201 values) costs microseconds. A small autoencoder forward pass would cost well under 1 ms. Latency is not the binding constraint; leak safety and information content are.
- With 3600 rows and SNR about 0.01, unsupervised fits of the natural structure are themselves noise-limited. Example: the α=10 ridge's estimation noise exceeds the natural signal (Q3, my check). Denoisers with many parameters would face the same problem [Inference].
- Any denoiser must also survive the window standardization. If denoised columns were re-inserted into the windows, per-row std statistics over them could reintroduce the 1/σ channel (`T1_decisions.md:L32`).

### Gaps
- No measured accuracy for any denoiser combined with the current HGB + window-standardization pipeline. All denoise comparisons predate T3 and used LR/SVM.
