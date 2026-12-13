# Per-row detection and neutralisation of saturation/clipping and calibration (gain/offset) shifts for C_ens (UCI-HAR features, cols 0-64 + 266-560)

Scope note on the corruption itself (from the repo, not literature). In `research/t4_robust/corrupt.py`, F5 kind 2 applies spikes, then clips every kept column into `[med + qlo*(1-q), med + qhi*(1-q)]`, with `q = min(0.45, 4s)` and `qlo/qhi` the training 1 % / 99 % quantiles measured from the median. The clipping is done per feature in feature space. It does not clip the raw signal. F1 is a per-column random offset (`N(0,1)*s*sd`), plus one physical gain per sensor (acc, gyro) applied by type (`L: g(v+1)-1`, `E: g^2(v+1)-1`, `S: g*v`, `I` unchanged), plus a bias on one gravity axis that is mirrored in the angle column. The UCI README states that "Features are normalized and bounded within [-1,1]" (`external_data/uci_raw/UCI HAR Dataset/README.txt`, line 57). So any physical identity between features (mean in [min,max], energy = mean^2 + std^2, Parseval) only holds after an unknown per-column affine map has been undone. This shapes every recommendation below.

## Q1. Detecting saturation/clipping from a single feature vector

### Takeaway
I found no published method for detecting clipping from one engineered HAR feature vector. The nearest literature is rule- or constraint-based data validation, which flags cross-column rule violations row by row, and raw-signal clipping detection (flat tops, peaks pinned at the sensor maximum). For this benchmark the strongest per-row signal is structural. After feature-space clipping, a row's cells collapse onto a single normalised edge position: `(x_j - med_j)/qhi_j` takes the same value `(1-q)` in many columns. In addition, no cell lies outside the training 1-99 % band, whereas a clean 360-column row is expected to have several such cells. Both checks are cheap and need only training statistics. Both are also fitted to the test primitive, so they must be reported as primitive-aware.

### Cited Findings
- Practical raw-signal clipping detectors look for flat stretches near the sensor maximum. The maintainer of GGIR (an accelerometer R package) notes that a clipping score which only flags signals staying close to the maximum range missed a case, and proposed an extra plausibility check on whether values cross the 1 g line. That is a cross-quantity consistency check. — [GGIR forum thread](https://groups.google.com/g/RpackageGGIR/c/RsSGjB-uanY/m/aLwQKgmqAwAJ)
- Clipped tibial acceleration shows "flat cut-offs" that hide the true peak. A restoration algorithm, interpolating from samples on either side of the flat section, was evaluated per axis with a ±16 g sensor against a ±200 g reference (peak differences of about -1.4 g). — [Sensors 2023, PMC10222349](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10222349/)
- MEMS accelerometers driven past the amplifier's dynamic range can report false values. Clipping can be asymmetric and leave a non-zero DC offset, so an offset shift is itself a clipping signature. — [Sensors 23(10):4609](https://www.mdpi.com/1424-8220/23/10/4609)
- Wearable medical devices (patents) detect amplifier-stage clipping and flag or correct the signal, because clipping distortion can cause false-positive or missed detections. — [US patent 8,798,729](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8798729)
- Constraint-based validation of tabular rows is an established pattern:
  - IBM's framework labels rows as inliers or outliers, has an LLM propose rules (including cross-column inequalities such as "column A < column B in every row"), and generates executable validators. — [arXiv 2509.10572](https://arxiv.org/html/2509.10572v1)
  - TDDA derives constraints (ranges and similar) from data and checks new data against them. — [TDDA docs](https://tdda.readthedocs.io/en/stable/_sources/constraints.md.txt)
  - RULEAD profiles data into binary features and learns rules that describe anomalous records. — [CEUR Vol-3433 paper13](https://ceur-ws.org/Vol-3433/paper13.pdf)
  - A 2026 ACL paper argues that distribution-only tabular anomaly detectors miss rule violations and guides detection with explicit rules. — [ACL 2026 long.297](https://aclanthology.org/2026.acl-long.297.pdf)
- TensorFlow Data Validation (the tool that grew out of Google's ML data-validation work) validates serving data against a schema of expected per-feature properties inferred from training statistics. It treats the auto-generated schema as a "best-effort" starting point that needs review. Its skew and drift checks compare distributions across batches, i.e. pooled statistics, which this project does not allow. — [TFDV guide](https://www.tensorflow.org/tfx/guide/tfdv)

### Inferences
- **D1, band-occupancy count (cheap, mostly primitive-agnostic).** Per row, count `n_out` = cells outside the training [q0.5 %, q99.5 %] band of their column, and `n_edge` = cells within ε of the training q1/q99. Calibrate the null distribution of `n_out` on training rows, per class or pooled. Under F5-sat, `n_out` drops to 0 for every q > 0. Under spikes and calibration it rises. The two-sided test separates clipping (too few extremes) from spikes and offsets (too many). The spikes added before clipping are clipped too, so they do not break the signature.
- **D2, common-edge-position mode (strong but primitive-aware).** Per row, compute `r_j = (x_j - med_j)/qhi_j` for cells above the median and `(x_j - med_j)/qlo_j` for cells below. Under F5-sat a large share of `r_j` equals exactly `1-q`. A histogram peak, or the count of `r_j` within 1e-6 of the row maximum, gives a near-perfect detector, and it also estimates q, which tells you which cells are censored. This detector exploits how the test primitive was constructed. Report it separately from primitive-agnostic results, and do not count it as generalisation evidence.
- **D3, learned consistency residuals (literature-backed analogue of "mean within [min,max]").** Because the features are min-max normalised to [-1,1], hand-written physical identities cannot be applied directly. Instead, on training rows only, fit small regressions inside each feature family and axis: `mean ~ f(min, max)`, `energy ~ f(mean, std)`, `iqr ~ f(std, mad)`, `fBodyAcc-energy ~ f(sum of bandsEnergy)` (a Parseval-type relation that does hold in the spectral block), and `angle(gravity) ~ f(tGravityAcc-mean)`. Use the per-row standardised residual vector as a constraint-violation score, as in learned-rule anomaly detection. Clipping every column independently breaks these relations because the clip bounds differ per column. Gain/offset errors break the offset-sensitive ones (angle vs gravity mean, energy vs mean). This is the most transferable detector, but it is untested here.
- **Routing, not repair, is the safe use of detection.** When D1, D2 or D3 fires, down-weight the time-domain and angle members (cols 0-64, 554-560) and up-weight the spectral member. The repo already shows a spectral-only LightGBM holds about 97 % under saturation, where C_ens falls to 78 % (cens_weakspots.md).

### Gaps
- I found no paper that evaluates clipping detection on derived feature vectors such as UCI-HAR's 561 features. All the clipping-detection evidence I found is for raw signals.
- I found no empirical accuracy for a consistency-residual detector on HAR. The expected detection AUC for D1 and D3 has to be measured in-repo.

## Q2. Feature transforms invariant to monotone clipping, scaling and offset

### Takeaway
Stisen et al. (SenSys 2015, 36 devices, 13 models) measured accelerometer zero-g offsets of -8.5 % to +7.5 % of g across devices. Time-domain features were hurt more by device biases than by sampling-rate effects. Frequency-domain features were hurt most overall, mainly by sampling-rate instability. Combining feature types, and using tree ensembles, gave the best cross-device scores. Gain invariance has a concrete form in this repo's own gain model: for non-negative level (L) and energy (E) columns, `(v+1)` is proportional to the raw value. So log-differences and ratios of `(v+1)` within one sensor cancel a physical gain exactly. Scale-free columns (type I: entropy, maxInds, meanFreq, skewness, kurtosis, arCoeff, and band-energy fractions) are untouched by gain by construction.

### Cited Findings
- Stisen et al. 2015: devices show different accelerometer biases and gains. "Averaged offset biases ... span from -8.5% to +7.5% of g (i.e., -0.83 m/s² to 0.74 m/s²)", with a mean absolute deviation of 0.35 m/s². "The biases for some tested devices correspond in magnitude to the acceleration as experienced during a train commute." — [Stisen et al., SenSys 2015 (author PDF)](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- Same paper on how feature types behave across devices:
  - All three types (time, frequency, ECDF) score similarly under 10-fold and leave-one-user-out validation, "but the frequency-domain features are impacted by far the most by the heterogeneities".
  - For time features, "sampling rate variability has less of an impact compared to the sensor biases".
  - Combining all three types beats any single type in every evaluation mode.
  - Ensemble learners "do well, likely due to their ability to abstract from ... characteristics particular to the used devices".
  - — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- Same paper, size of the device effect: average F1 is 91.0 % under 10-fold CV, 66.7 % under leave-one-user-out, 56.4 % when training on only one device model, and 77.7 % intra-model-leave-one-device-out. Training per phone model is worth "up to 30 percentage points" for some learner and feature combinations. — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- Stisen's mitigation clusters devices on median sensor bias and sampling-rate statistics and trains one classifier per cluster: intra-cluster leave-one-user-out F1 is 69.1 % vs 66.7 %. This needs device-level (pooled) statistics, so it does not fit the per-row constraint. — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf); dataset: [UCI HHAR](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition)
- Stisen's frequency features are themselves normalised (normalised spectral coefficients, entropy, dominant frequency with normalised magnitude), i.e. gain-free by design. ECDF features (Hammerla-style, 30 bins) were best after PCA, because they avoid PCA's "blind normalization problem". — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- A review of HAR under data heterogeneity lists the device-side causes as sensor biases (poor quality or damage), differing sampling-rate settings, and sampling-rate instability under I/O load. — [Ye et al., arXiv 2403.15422](https://arxiv.org/html/2403.15422v1)
- Per-instance normalisation (RevIN: standardise each window with its own statistics, then restore) is a common plug-in against distribution shift in time-series models. A 2026 ablation study finds several RevIN components redundant or harmful and disputes the claim that it mitigates distribution shift. — [RevIN, ICLR 2022](https://iclr.cc/virtual/2022/poster/6034); [Berthelier et al., arXiv 2603.11869](https://arxiv.org/abs/2603.11869)

### Inferences
- **Exact gain-invariant re-parameterisation for this feature set.** The repo's gain model is `L: v -> g(v+1)-1` and `E: v -> g^2(v+1)-1`. This holds when the column's raw minimum is about 0 before UCI's [-1,1] scaling. Under it:
  - `log(v_a+1) - log(v_b+1)` is exactly gain-invariant for any two L columns of the same sensor, e.g. std/mad, iqr/std, max/mean on fBodyAcc and fBodyAccMag.
  - It is also exactly gain-invariant for any two E columns, e.g. each bandsEnergy over that axis's energy, which is the band-energy fraction.
  - Proposed feature block: per sensor (acc, gyro), take every L and E column, compute `u = log(v+1+δ)`, and subtract the sensor's mean of u (separately for L and E). That is z-scoring within the feature family in log space.
  - Caveats: (a) the -1 floor is only approximately the raw zero for mean-type columns of signed signals, so restrict this to non-negative spectral magnitudes and dispersion statistics; (b) log of a value near 0 needs a δ floor.
- **Clipping invariance needs rank- or quantile-based features, but only within a row.** Per-row ranks across columns are invariant only to a monotone map applied identically to all columns. F5 uses a different bound per column, so cross-column ranks are not invariant to it. What does survive per-column clipping: (i) features whose clean values lie inside the shrunk band anyway, typically central, low-variance spectral columns (consistent with the 97 % spectral LightGBM); and (ii) signs and coarse bins, e.g. "above or below the median", which clipping toward the median never flips. A binarised or 3-level quantile encoding of the gravity columns (sign of tGravityAcc-mean per axis, angle sign) keeps the lay/sit/stand orientation cue under clipping. Clean-accuracy cost is unknown. Expect a small one, since sit and stand are mostly separated by fine posture-angle differences that coarse bins lose.
- **Static-class mechanism.** Lay separates from sit and stand through gravity direction (the extremes of tGravityAcc-mean and angle(X, gravityMean)). Clipping to a pooled-class band moves lay toward the band edge shared with sit, so a per-row orientation feature that survives clipping (the sign or argmax axis of the gravity vector, as an integer category) is the targeted fix. The relative order of the three tGravityAcc-mean axes within the row is unchanged unless the clip bounds reorder them. Verify this empirically.
- **Calibration (F1):**
  - Per-sensor physical gain is cancelled by the log-ratio block above.
  - The single-axis gravity bias is not cancelled by any within-row normalisation. It is a real offset; only a gravity-norm constraint can address it (|gravity| = 1 g, Stisen's static-calibration idea, which D3 can check through the residual of angle vs gravity-mean).
  - The per-column random offsets of `s*sd` are not physical and cannot be removed per row in principle, because each column moves independently. The only defences are robust losses or down-weighting (Q3) and the existing calibration-copy augmentation.

### Gaps
- I found no paper that measures UCI-HAR-style 561-feature classifiers under device gain/offset with these log-ratio features. Stisen did not report gain-invariant feature variants.
- I could not confirm the claim, raised by a secondary source, that FFT and ECDF transformations cost about 13 % accuracy on HHAR. It comes from a different paper and is left out.
- Whether the UCI per-column minimum equals raw 0 for spectral L and E columns is assumed by the repo's `_phys_gain` model, not verified from the raw signals.

## Q3. Model-side handling: censoring, augmentation, trees vs RBF, reweighting

### Takeaway
There is no off-the-shelf learner for censored covariates in classification. Censored-outcome trees (Grabit, TOBART) handle censored targets, not features. The practical route is missing-not-at-random handling: flag detected pinned cells, then either let gradient-boosted trees route them through a learned NaN default branch, trained with random masking, or impute with a truncated (left- or right-censored) imputer that respects the bound, as in QRILC and GSimp from metabolomics. Tree ensembles are generally more robust than rotation-invariant learners to irrelevant or noisy features and to device heterogeneity. Stisen found ensembles best cross-device. Grinsztajn et al. found trees more robust to uninformative features than neural networks.

### Cited Findings
- Censored-target trees: TOBART-1 (Bayesian additive trees for censored outcomes) beats Grabit (Tobit gradient boosting) in its authors' simulations. This covers censored targets only. — [arXiv 2211.07506](https://arxiv.org/html/2211.07506v4); [Stat. & Computing 2024](https://link.springer.com/article/10.1007/s11222-024-10434-4)
- Detection-limit covariates: a truncated-normal model with censoring beats Tobit regression and simple substitution (preprint). — [arXiv 1911.11221](https://arxiv.org/pdf/1911.11221)
- Left-censored (limit-of-detection) imputation treats the values as missing-not-at-random:
  - QRILC draws from a truncated distribution fitted by quantile regression.
  - GSimp, a Gibbs sampler starting from QRILC values, beats half-minimum, QRILC and kNN-TN in its authors' benchmarks (self-reported). Its default upper bound for censored values is the minimum observed value. — [Wei et al., PLoS Comput Biol 2018](https://ideas.repec.org/a/plo/pcbi00/1005973.html); [GSimp repo](https://github.com/WandeRum/GSimp); [arXiv 2306.07239 (independent use, ~10 % censoring)](https://arxiv.org/pdf/2306.07239)
- Trees vs rotation-invariant learners: random rotations reverse the performance order, and neural networks degrade more than trees when uninformative features are added. Rotation invariance is "not desirable" for tabular data. — [Grinsztajn et al., NeurIPS 2022, arXiv 2207.08815](https://arxiv.org/abs/2207.08815)
- Cross-device HAR: ensemble learners (random forest) were best under heterogeneity in Stisen. For SVM and k-NN, the heterogeneities hit the scores about equally across evaluation modes. — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- Magnitude augmentation (scaling by a random scalar, smooth magnitude warping) raised wearable-sensor classification from 77.54 % to 86.88 % in Um et al. 2017. The authors warn that scaling can change labels when classes differ by motion intensity. — [Um et al., ICMI 2017, arXiv 1706.00527](https://arxiv.org/pdf/1706.00527)

### Inferences
- **Why both members collapse.**
  - RBF-SVM: a clipped row sits at a smaller distance from the pooled training centre. The RBF kernel favours whichever class has support nearest that centre (sit), which matches "everything static becomes sit".
  - XGBoost: its splits on gravity and angle columns at extreme thresholds are never crossed once the column is clipped below them.
  - Neither member has a NaN route for "value unknown but at least this extreme".
- **M-a, censored-as-missing with a native NaN path (XGBoost/LightGBM).** At training time, randomly mask whole family-by-type groups to NaN (already partly done by E3/F4-style handling) so the trees learn default directions. At test time, set cells flagged by D1/D2 (pinned at a row-estimated edge) to NaN instead of KNN-imputing them. Better: replace them with a one-sided-truncated KNN imputation that only accepts donor values beyond the bound, QRILC-style. This turns "clipped toward the middle" into "unknown but extreme", which preserves the lay cue.
- **M-b, clipping-family augmentation is constrained by the protocol.** Training with F5's clip primitive cannot be credited on F5 (the leave-one-family-out rule). An allowed proxy is monotone compressive warps of each column toward its median, e.g. `med + tanh(a(x-med))/a` per family with random a. That differs from hard clipping, so it can be evaluated on F5 when it comes from a different family, or from no test family at all. Report the clean-accuracy cost. Expect about a 0.5-2 point drop on sit/stand, based on the label-changing caveat in Um et al.; this estimate is unverified.
- **M-c, gated feature-group reweighting.** Use soft-vote weights conditioned on the D1/D3 score: with no flag, the current C_ens; when flagged, weights shift to the spectral-only LightGBM (or an XGBoost restricted to the spectral and log-ratio block). The clean cost is set by the false-positive rate of the gate on clean rows. If the gate fires on fewer than 1 % of clean rows and the spectral member is about 97 % accurate, the clean-accuracy cost is under 0.1 points.
- **M-d, member replacement.** Replacing the RBF-SVM member with a tree learner on scale-free columns, rather than adding one, follows the Stisen and Grinsztajn evidence. It may cost clean accuracy, since the SVM is likely the stronger member on sit/stand under clean conditions in this repo; measure it.

### Gaps
- I found no published head-to-head of RBF-SVM vs gradient-boosted trees under test-time feature clipping. The mechanism above is inferred.
- I found no evidence on truncated KNN imputation for classification inputs; QRILC and GSimp were evaluated for metabolomics statistics, not for downstream classifier accuracy.
- The augmentation sizes and clean-accuracy costs above are estimates to be measured, not cited figures.

## Q4. Evidence for per-sensor gain/offset invariance via within-row normalisation, ratios, or within-family z-scoring

### Takeaway
The literature supports per-instance normalisation and normalised (ratio-type) spectral features as the standard ways to absorb device gain, but the evidence is indirect and mixed. Stisen used normalised spectral features yet found them the most device-sensitive, because of sampling-rate jitter rather than gain. The 2026 RevIN ablation disputes that per-instance normalisation by itself mitigates shift. Offsets are the harder half: Stisen's device biases reach ±8 % of g and are not removable by any within-row scaling.

### Cited Findings
- Device offsets (-0.83 to +0.74 m/s², mean absolute deviation 0.35 m/s²) were measured with devices static in six orientations. Static calibration against |g| is the identification route. — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- Normalised spectral coefficients and entropy were Stisen's frequency features, and they still suffered most under heterogeneity, attributed to sampling-rate instability, especially under multitasking. — [Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)
- RevIN (per-instance standardise and restore) vs the 2026 ablation disputing its shift-mitigation claim. — [RevIN repo](https://github.com/ts-kim/RevIN); [arXiv 2603.11869](https://arxiv.org/abs/2603.11869)

### Inferences
- C_ens already applies per-row window standardisation across all 360 columns. That cancels one global affine factor per row, but the repo's F1 applies different gains per sensor and different transforms per type (L, E, S). So a single per-row z-score cannot cancel them. Within-row z-scoring per (sensor × type) group in log(v+1) space, as in Q2, is the matching invariance. It aligns with the repo's existing `family_type_groups` helper (`src/layout.py`).
- For the gravity-axis bias, add per-row gravity-geometry features: the normalised gravity direction, and the residual between angle columns and tGravityAcc-mean directions. Use them as a D3 detector and as inputs. Do not expect them to be invariant.

### Gaps
- I found no study that isolates within-family z-scoring of engineered features as a fix for cross-device gain. The claimed invariance rests on algebra under the repo's gain model, not on external evidence.

---

**Ranked per-row methods (synthesis; costs are estimates unless measured in-repo):**

1. **Saturation-gated routing to a spectral or scale-free member (M-c with D1 or D3).** Evidence: the in-repo spectral-only LightGBM holds 97 % under saturation, vs 78 % for C_ens. Expected clean cost: under 0.2 points if the gate's false-positive rate is about 1 %.
2. **Gain-invariant log-ratio block, per (sensor × L/E type), within-row z-scored (Q2).** Exact under the repo's gain model, so it targets the F1 gain component. Expected clean cost: about 0-1 point. It must be added to the existing columns, not replace them.
3. **Censored-as-missing (M-a): flag pinned cells, then native NaN routing in the trees or one-sided truncated imputation.** Evidence: MNAR, limit-of-detection imputation literature (QRILC, GSimp). Clean cost: about 0 if the detector is specific.
4. **Clipping-surviving orientation encoding:** gravity-axis sign or argmax category and angle sign, as categorical inputs that fix lay vs sit/stand under clipping. Clean cost: small, unmeasured.
5. **Monotone compressive-warp augmentation (M-b).** Evaluate leave-one-family-out. Expected clean cost: 0.5-2 points on sit/stand (inferred from Um et al.'s label-change caveat).
6. **Learned consistency-residual detector (D3)** as a shared flag for both clipping and offset. This is the most transferable approach but also the least tested.
7. **D2 common-edge-mode detector.** Near-perfect on F5 by construction, so report it only as an upper bound that knows the primitive.
