# Validating robustness to unseen corruption without overfitting or leakage (small-data HAR, 561 precomputed features, nested leave-one-device-out CV)

Scope: concrete protocol recommendations for a 2-device, ~7.2k-row, 561-feature HAR classifier (UCI-HAR-style features) evaluated by nested leave-one-device-out (LODO) CV. Covers which corruptions to test, how to hold out corruption families, how to control selection bias when many configurations are screened, how to report results, and the main pitfalls. Constraint throughout: each test row is processed on its own, with no pooled test statistics.

Project context (from repo `TASKS.md`, not external): the features are precomputed. The data has an injected artifact in columns 65–265 (class-dependent noise whose per-row std predicts class at ~98%). So "corruption" here acts on *feature vectors*, not raw signals, unless signals are re-simulated.

---

## Q1. Sensor-realistic corruption taxonomy for IMU/HAR, and how each corruption shows up in precomputed features

### Takeaway
There is no standard, community-accepted corruption benchmark for wearable HAR (the HAR equivalent of ImageNet-C). Papers build their own corruption generators, mostly around **missingness** (points, blocks, axes, modalities, nodes) and **additive noise**. Device-shift work adds **sampling-rate differences** and **sensor heterogeneity** (bias, gain, misalignment). Build a taxonomy from the physical MEMS error model plus missingness/transport faults, grouped into *families*, so whole families can be held out.

### Cited Findings
- A search found no dedicated standardized sensor-corruption benchmark for wearable HAR. Recent papers define their own corruption models, so cross-paper numbers are not comparable. WHAR Arena (2026) standardizes 30 HAR datasets under a cross-subject protocol but targets comparability, not corruption — [WHAR / search summary, arXiv 2606.13194](https://arxiv.org/html/2606.13194)
- **Missingness-conditioned fusion (arXiv 2605.00913)** defines five HAR failure modes:
  1. point missingness ("isolated samples", rate ρ_pt);
  2. temporal-block missingness ("contiguous temporal gaps", ρ_blk);
  3. axis failure (m_ax of C−1 axes);
  4. modality dropout;
  5. node dropout.

  Test corruptions "use the same five failure types as training". Testing uses three fixed severities per mode with fixed seeds. Results are reported as macro-F1 plus Worst / Mixed / Drop summaries. Datasets: PAMAP2, WISDM, Opportunity — [arXiv 2605.00913](https://arxiv.org/html/2605.00913)
  - Note: because train and test failure types are identical, this paper measures *seen*-corruption robustness, not unseen. That is the opposite of the ImageNet-C rule (Q2).
- **Centaur (Xaviar et al., IEEE JSEN 2024 / arXiv 2303.04636)** uses these corruption modes: random noise, consecutive missing data, sensor-level dropout, and combined noise + missingness across channels. It was evaluated on five multimodal HAR datasets — [arXiv 2303.04636](https://arxiv.org/pdf/2303.04636); [JSEN 2024 pdf](https://cs.ualberta.ca/~oardakan/files/jsen2024.pdf)
- **Selective TTA for multimodal time series (arXiv 2610.07499)** evaluates DSADS, PAMAP2, DaliaHAR and WESAD with macro-F1 across modality-subset and corruption conditions. It is the most benchmark-like corruption setup found, though I did not read the full text — [arXiv 2610.07499](https://arxiv.org/pdf/2610.07499)
- **Sampling-rate heterogeneity** (Hasegawa 2021, arXiv 2101.00812):
  - Citing Stisen et al. 2015, "sensor characteristics, such as sampling rate, vary between devices". Android lets apps change sampling intervals.
  - HASC data ranged 25–100 Hz.
  - A conventional CNN got 85.5% at 100 Hz and 74.7% at 6.25 Hz. At *untrained* rates it fell to 59.2% (5 Hz) and 39.2% (4 Hz).
  - Downsampling augmentation (low-pass before decimation "to prevent aliasing errors") raised 6.25 Hz accuracy to 82.3%, but did not help on a real 40 Hz test set.

  — [arXiv 2101.00812](https://ar5iv.labs.arxiv.org/html/2101.00812)
- **Stisen et al. 2015 ("Smart Devices are Different")** studied 36 smartphones/smartwatches (13 models, 4 manufacturers). It found that sensor and sensor-handling heterogeneities "impair HAR performances significantly", and that the effect varies by device and recognition technique — [SDU portal](https://portal.findresearcher.sdu.dk/da/publications/smart-devices-are-different-assessing-and-mitigating-mobile-sensi/)
- **Physical MEMS error model** (the basis for "realistic new device" corruptions):
  - deterministic errors are bias, scale factor, and non-orthogonality/axis misalignment, with noise and drift as random errors — [PMC9964833](https://pmc.ncbi.nlm.nih.gov/articles/PMC9964833)
  - the sensitivity matrix decomposes into a diagonal scale-factor matrix and an upper-triangular misalignment matrix; MEMS calibration often uses diagonal scale + bias — [arXiv 2306.06144](https://arxiv.org/pdf/2306.06144)
  - for consumer MEMS gyros, non-orthogonality is small relative to bias and scale-factor errors — [arXiv 2004.04707](https://arxiv.org/pdf/2004.04707)
  - bias is commonly modeled as a random walk (drift), scale as constant or slowly varying, and noise as zero-mean Gaussian — [arXiv 2601.08248](https://arxiv.org/pdf/2601.08248)
  - gyro bias and scale-factor errors depend on temperature, and cross-axis sensitivity comes from mounting stress — [USPTO 8626465](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8626465)
  - across five smartphones, bias values differed by device — [MDPI Sensors 23(17):7609](https://mdpi.com/1424-8220/23/17/7609)
- **Video corruption benchmarks add temporal corruptions** (frame-rate conversion, packet loss) on top of per-frame corruptions. This is precedent for including *rate* and *packet-loss* families in a time-series taxonomy — [Mini Kinetics-C / SSV2-C, arXiv 2110.06513](https://www.arxiv.org/pdf/2110.06513)
- Time-series fault benchmarks exist for *forecasting* (SensorFault-Bench, TS-Fault), not classification — [arXiv 2605.10822](https://arxiv.org/html/2605.10822); [arXiv 2606.18539](https://arxiv.org/html/2606.18539)
- **UCI HAR pipeline facts** (what the 561 features are computed from): 50 Hz accelerometer + gyroscope (Galaxy S II at the waist), a Butterworth low-pass filter splitting body vs gravity acceleration with a 0.3 Hz gravity cutoff, 2.56 s windows with 50% overlap (128 readings), and 561 time- and frequency-domain features per window — [UCI ML Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- Older HAR evaluation-pitfall work argues that common validation protocols inflate wearable HAR accuracy — [Jordao et al., arXiv 1806.05226](https://arxiv.org/pdf/1806.05226)

### Inferences
- **Proposed corruption families** (each family has 2–3 types and 5 severities, defined *before* any experiment). Each entry notes how the corruption shows up in UCI-HAR-style features (time-domain mean/std/mad/max/min/energy/iqr/entropy/arCoeff/correlation, and FFT-domain meanFreq/bandsEnergy/skewness/kurtosis/maxInds, plus angle features).
  1. **Calibration / gain family**
     - Per-axis **bias**: shifts the mean, min, max and `angle()` features. Std, mad, iqr and FFT bands above DC are mostly unchanged. Energy changes (it includes the squared mean). Jerk signals are unaffected, because a derivative removes a constant bias.
     - Per-axis **gain/scale**: multiplies std, mad, max, min and iqr linearly and energy quadratically. Correlation and arCoeff are largely unchanged (they are scale-invariant).
     - **Gain between sensors** (accelerometer vs gyroscope) shifts one whole sensor block.
  2. **Geometry family**
     - **Axis misalignment / small rotation** (device worn differently): mixes X/Y/Z features. Magnitude (`Mag`) features are nearly invariant. Correlation features and gravity `angle()` features change strongly.
     - **Axis swap/sign flip** (different phone orientation conventions): a permutation within the per-axis feature blocks.
  3. **Spectral / timing family**
     - **Sampling-rate difference / resampling** (e.g., 25–100 Hz devices resampled to 50 Hz): low-pass content changes. bandsEnergy in high bands collapses, and meanFreq and maxInds shift.
     - **Timing jitter** (non-uniform timestamps): broadband FFT leakage, and changes to entropy and arCoeff.
  4. **Noise family**
     - **Additive white noise**: raises std, mad, entropy and high-band energy. Jerk features are amplified most, since differentiation boosts high-frequency noise.
     - **Quantization** (coarser ADC): small, mostly entropy/high-frequency effects.
     - **Bias random-walk drift** within the window: a low-frequency trend that affects the mean and low FFT bins.
  5. **Missingness / transport family**
     - **Dropout of samples or packet loss**: zero-fill or hold gives spikes and steps. These raise high-band energy and kurtosis and lower entropy.
     - **Missing axis/sensor** (gyroscope absent): about half of the 561 features become constant or NaN.
     - **Stuck value**: std≈0, entropy collapses, energy goes to mean².
  6. **Range family**
     - **Saturation/clipping** (lower ±g range on the new device): truncates max and min and lowers std/energy at high-intensity activities. This is class-dependent, since it hurts walking-downstairs more than sitting.
- **Two ways to inject corruption**, a key design choice for precomputed features:
  - **(a) Signal-level**: re-derive features from raw inertial signals, if the UCI raw `Inertial Signals` files are available in the release. This is the realistic route.
  - **(b) Feature-level surrogates**: per-feature-group affine shifts and gains, block masking, and noise scaled by train-fold feature std.

  Use (a) for the headline robustness claims, and label (b) explicitly as "feature-space perturbation", which is a different and less physical claim.
- Corruptions that the injected column 65–265 artifact touches (noise std that grows with class) need special handling. A "noise robustness" test that changes per-row std in those columns interacts with a known shortcut. Report results with and without that block.
- The UCI preprocessing details beyond the UCI page (median filter, 20 Hz Butterworth noise filter, features scaled to [-1, 1]) come from the dataset README and were not verified here. If features are normalized per dataset to [-1, 1], realistic corruptions can push values outside [-1, 1]. Do not clip them using statistics computed from test data.

### Gaps
- No standardized HAR corruption benchmark with mCE-style baselines was found. Severity scales for HAR corruptions have to be defined by the project, not borrowed.
- No source quantified how each MEMS error type changes the specific 561 UCI features. The mapping above is my analytic reasoning from the feature definitions, not an empirical citation.
- Typical magnitudes of smartphone bias, gain and misalignment (e.g., mg / % / degrees) were not extracted. Pull them from the MEMS references if severities need physical grounding.

---

## Q2. Leave-one-corruption-family-out evaluation, the ImageNet-C rule, mCE / relative CE, and worst-case reporting

### Takeaway
The ImageNet-C convention is explicit: **training must not use the test corruptions**. AugMix even removed augmentation operations that resembled test corruptions so the two sets would be disjoint. ImageNet-C also shipped a *separate validation set of corruptions* (one per category) for model selection. Copy this structure: an augmentation family, a validation family, and a held-out test family, all disjoint. Report CE normalized to a fixed baseline, relative CE, and worst-case or tail metrics.

### Cited Findings
- ImageNet-C: "Our benchmark tests networks with ImageNet-C images, but networks should not be trained on these images." Also: "Networks should be trained on datasets such as ImageNet and not be trained on ImageNet-C corruptions." — [Hendrycks & Dietterich 2019](https://ar5iv.labs.arxiv.org/html/1903.12261)
- ImageNet-C has 15 corruption types in four categories (noise, blur, weather, digital), each at five severities — [Hendrycks & Dietterich 2019](https://ar5iv.labs.arxiv.org/html/1903.12261)
- **CE** sums a model's error over five severities and divides by AlexNet's summed error on the same corruption ("We adjust for the varying difficulties by dividing by AlexNet's errors"). **mCE** is the mean CE over corruptions. **Relative mCE** measures degradation relative to each model's own clean error: "This measures the relative robustness or the performance degradation when encountering corruptions." — [Hendrycks & Dietterich 2019](https://ar5iv.labs.arxiv.org/html/1903.12261)
- **Held-out validation corruptions**: speckle noise, Gaussian blur, spatter and saturate, "one corruption type for each noise, blur, weather, and digital category in the validation set". The paper warns: "Directly fitting the types of ImageNet-C corruptions should be avoided." — [Hendrycks & Dietterich 2019](https://ar5iv.labs.arxiv.org/html/1903.12261)
- AugMix: "we remove the contrast, color, brightness, sharpness, and Cutout operations" so that "our set of operations and the ImageNet-C corruptions are disjoint". Appendix: "they may overlap with ImageNet-C test set corruptions". Also: "ImageNet-C corruptions are encountered only at test time and not during training." — [Hendrycks et al. 2020, AugMix](https://arxiv.org/html/1912.02781v2)
- AugMix's Jensen-Shannon consistency loss minimizes "the Jensen-Shannon divergence among the posterior distributions of the original sample" and its augmented variants. It is a train-time-only regularizer, so it does not violate per-row test processing — [AugMix](https://arxiv.org/html/1912.02781v2)
- Counter-example in HAR: arXiv 2605.00913 evaluates on "the same five failure types as training". Its robustness numbers are therefore *in-distribution* corruption robustness, and it reports "Worst" and "Mixed" summaries alongside the average — [arXiv 2605.00913](https://arxiv.org/html/2605.00913)

### Inferences
- **Recommended protocol: corruption-family cross-validation inside the outer LODO loop.**
  1. Fix K corruption families (Q1 lists six) before any experiment. Freeze the generator code and seeds, and hash or commit them.
  2. Split families into three roles, ImageNet-C style:
     - **Aug-train families**: may be used for training augmentation.
     - **Validation families**: may be used to select hyperparameters, including augmentation strength.
     - **Test families**: never touched until the final run.
  3. Better for a small project: **leave-one-family-out (LOFO)**. For each family f, train and select using the other families only, then evaluate on f. Report per-family and mean results. This gives K "unseen" estimates instead of one arbitrary split.
  4. Nest this inside outer LODO: the outer test device is corrupted with family f, and the model never saw that device or that family.
  5. Also keep one **"never-augmented" sealed family** that no configuration ever trains on (e.g., saturation/clipping, or the rate/timing family). It is the closest analogue of ImageNet-C's untouched test set.
- **Disjointness has to be semantic, not just nominal.** Following AugMix, if training augmentation includes "random per-block gain", then "per-axis gain" is *not* an unseen family. Group corruptions by the *feature-space signature* they produce (Q1 mapping), not by name. Gaussian feature noise in training, for example, overlaps quantization and jitter at the feature level.
- **Metrics:**
  - per family f and severity s: macro-F1 (or error), averaged over corruption random seeds;
  - CE_f = Σ_s E(model, f, s) / Σ_s E(baseline, f, s), with the baseline fixed before experiments (e.g., the plain standardized RBF-SVM or logistic regression);
  - mCE = mean_f CE_f;
  - relative CE_f = Σ_s [E(model, f, s) − E_clean(model)] / Σ_s [E(baseline, f, s) − E_clean(baseline)].
- **Tail reporting:** worst family-severity cell; the 5th percentile of per-row-seed macro-F1 across corruption draws; and the worst outer fold (with only 2 devices, report both folds, never only the mean).
- **Severity curves:** macro-F1 vs severity 0–5 per family, both models on one plot. The area under the curve equals the CE numerator.

### Gaps
- No HAR paper was found that implements a true leave-one-corruption-family-out protocol. This recommendation transfers the ImageNet-C/AugMix logic and is not an established HAR practice.
- No source gave guidance on how many corruption seeds per cell are enough. A bootstrap over seeds is suggested in Q3.

---

## Q3. Selection-bias controls when screening hundreds of configurations

### Takeaway
Choosing the best of many configurations using the same CV estimate you then report is optimistically biased. Varma & Simon showed near-zero error estimates on data with no real class difference. Cawley & Talbot show that selection overfitting is as large as differences between algorithms. Controls:
- nest *all* selection (including augmentation choice and corruption-strength tuning);
- freeze a pre-registered shortlist;
- confirm the winner on untouched seeds and families;
- use McNemar-type paired tests with a family-wise correction;
- report the total number of configurations tried (REFORMS 5a/5d).

### Cited Findings
- Varma & Simon 2006: the CV error of the classifier with tuned parameters "was found to be a substantially biased estimate of the true error". Error estimates came out close to zero even when the classes had no real difference. "A nested CV procedure provides an almost unbiased estimate of the true error." — [BMC Bioinformatics 7:91](https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873)
- Cawley & Talbot 2010: low variance of the selection criterion is "at least as important" as unbiasedness. Overfitting in model selection is "often of comparable magnitude to differences in performance between learning algorithms". "Some common performance evaluation practices are susceptible to a form of selection bias." — [JMLR 11](https://www.jmlr.org/papers/v11/cawley10a.html)
- Tibshirani & Tibshirani 2009 proposed a cheaper bias correction for the minimum CV error, as an alternative when nested CV is too expensive — [Tibshirani cvbias](https://www.stat.cmu.edu/~ryantibs/papers/cvbias.pdf)
- Dietterich 1998: McNemar's test has low Type I error and is "the only test with acceptable Type I error" for algorithms that can be run only once. 5×2cv is slightly more powerful and recommended when algorithms can be run 10 times. The 10-fold CV paired t-test has elevated Type I error — [Dietterich 1998, Neural Computation 10(7)](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)
- Bouthillier et al. 2021: data sampling, initialization and hyperparameter choice cause substantial variance in benchmark results. Randomizing more sources of variation approximates the ideal estimator at a 51× compute reduction — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098)
- REFORMS checklist items:
  - 5a: "Detailed descriptions of all models trained"
  - 5d: "Method for selecting the model(s) reported"
  - 5e: hyperparameter-tuning details
  - 7b: uncertainty estimates
  - 7c: "Justification for the choice of statistical tests"
  - 8b: "Contexts in which the authors do not expect the study's findings to hold"

  The guidance warns against "choosing the one with the best performance on the holdout set" — [REFORMS, arXiv 2308.07832](https://arxiv.org/html/2308.07832)

### Inferences
- **Concrete protocol for this project:**
  1. **Pre-register** in a committed markdown file with a timestamped git commit, before the confirmation run:
     - corruption families, severities, seeds;
     - the roles of the families (aug / val / test);
     - the primary metric (e.g., mean over outer folds of family-mean macro-F1 at severity 3);
     - the baseline used for CE normalization;
     - the shortlist of ≤3 candidate configurations;
     - the decision rule.
  2. **Screen** hundreds of configurations only on the inner loop, using validation families and screening seeds. Log every configuration tried, and report the count.
  3. **Confirm** the shortlist on fresh corruption seeds and the sealed test families, under outer LODO, exactly once. Report the confirmation numbers as the headline. Screening numbers go in an appendix and are labeled as optimistic.
  4. **Winner's curse:** show the gap between screening and confirmation scores for the selected configuration. If it is large, say so. Another check: rerun the whole selection procedure with labels permuted. A near-chance result confirms the pipeline does not leak.
- **Statistical tests:**
  - Per outer fold and per corruption cell, use exact (binomial) McNemar on paired per-row predictions of the candidate vs the baseline.
  - With 2 devices, 5×2cv is not natural. Use McNemar per fold, and combine across folds and families with a **Holm–Bonferroni** correction over the pre-registered comparisons only. Holm and Bonferroni are standard family-wise error controls; their primary sources were not fetched in this session.
  - Report effect size (Δ macro-F1) with a **paired bootstrap CI** that resamples rows within a fold.
  - Do not claim "more robust" from a single fold.
- Corrupted rows of the same test device come from the same clean rows, so they are not independent across severities. Test each (family, severity) cell separately, or aggregate first and test once. Do not pool across severities as if the samples were independent.
- With only 2 outer folds, fold-level variance is barely estimable. Say explicitly that generalization to a *third* device is untested. This matches REFORMS 8a/8b on limits.

### Gaps
- The primary sources for Holm 1979 and for "winner's curse in ML benchmarks" were not fetched. Cite Holm, S. (1979), *Scand. J. Statistics* 6:65–70, directly if needed.
- Recommendations from the full text of Bouthillier et al. (probability of outperforming, thresholds) were not verified; only the abstract was read.

---

## Q4. How strong projects and papers argue "prepared for unknown corruption": robustness cards and severity curves

### Takeaway
The persuasive format is a one-page **model info sheet / robustness card** combining:
- an argument that the evaluation is leakage-free (Kapoor & Narayanan's model info sheet);
- the REFORMS reporting items;
- ImageNet-C-style per-family severity curves with mCE and relative mCE against a named baseline;
- an explicit list of what was *not* tested.

### Cited Findings
- Kapoor & Narayanan propose a **model info sheet**, "inspired by Mitchell et al.'s model cards". "The template consists of precise arguments needed to justify the absence of leakage." It needs computational reproducibility to verify, and it cannot prevent false claims, only make errors easier to see — [reproducible.cs.princeton.edu](https://reproducible.cs.princeton.edu/)
- Leakage is widespread: errors were found in 17 fields, affecting 329 papers, with a taxonomy of 8 leakage types — [Kapoor & Narayanan, arXiv 2207.07048](https://arxiv.org/abs/2207.07048)
- REFORMS asks for:
  - the population and distribution the claim covers (1a);
  - evidence of external validity (8a);
  - contexts where findings are not expected to hold (8b).

  — [REFORMS](https://arxiv.org/html/2308.07832)
- The ImageNet-C reporting template is per-corruption CE, mCE, relative mCE, and five severities per corruption — [Hendrycks & Dietterich 2019](https://ar5iv.labs.arxiv.org/html/1903.12261)

### Inferences
- **Suggested robustness card contents:**
  1. **Claim scope:** "unseen device of the same phone class, same waist placement, corruptions in families F1..F6 up to severity 5". Also state what is not covered (other placements, unseen activity types, adversarial attacks).
  2. **Protocol diagram:** outer LODO × leave-one-family-out, with the aug/val/test family roles and seeds.
  3. **Table:** clean macro-F1 per fold; per-family CE and relative CE; mCE; worst cell; p5 across seeds.
  4. **Severity curves** per family, model vs baseline, with bootstrap bands.
  5. **Selection log:** number of configurations screened, screening vs confirmation score, and the pre-registration commit hash.
  6. **Leakage checklist:**
     - scalers and selectors fit on training folds only;
     - per-row test processing;
     - corruption generator parameters never fit to test data;
     - a check for the column 65–265 shortcut.
  7. **Known failure modes:** the worst family, with an explanation tied to the feature mapping in Q1.

### Gaps
- No specific course-project or grader rubric on "robustness cards" was found. The card format is synthesized from model info sheets, REFORMS and ImageNet-C.

---

## Q5. Pitfalls: augmentation that leaks test corruption structure, tuning on held-out corruptions, transductive test-time adaptation

### Takeaway
Three classes of leakage inflate robustness claims:
- train-time augmentation that overlaps the test corruptions, in signature and not just in name;
- selecting hyperparameters or augmentation strengths using the "unseen" families;
- test-time methods that pool statistics across test rows (batch-norm or statistics adaptation, transductive standardization).

TTA also makes model selection unreliable, even with labels available.

### Cited Findings
- AugMix removed operations that "may overlap with ImageNet-C test set corruptions" so the sets were disjoint — [AugMix](https://arxiv.org/html/1912.02781v2)
- ImageNet-C: "Directly fitting the types of ImageNet-C corruptions should be avoided." Validation corruptions are provided separately for selection — [ImageNet-C](https://ar5iv.labs.arxiv.org/html/1903.12261)
- TTAB (Zhao et al., ICML 2023):
  - "choosing appropriate hyper-parameter, especially for model selection, is exceedingly difficult due to online batch dependency", and this holds "even given the labels of test examples";
  - TTA effectiveness depends heavily on the pre-trained model;
  - no method handles all shift types;
  - good OOD augmentation practice "leads to adverse effects for TTA".

  — [On Pitfalls of Test-Time Adaptation](https://proceedings.mlr.press/v202/zhao23d.html); [arXiv 2306.03536](https://arxiv.org/abs/2306.03536)
- The online-TTA survey reports that many OTTA methods depend on large batch sizes, and that stability is crucial at batch size 1 — [arXiv 2310.20199](https://arxiv.org/pdf/2310.20199)
- Leakage types include "Pre-processing on train and test sets together", "Feature selection on train and test set", "Duplicates across train-test split" and "Non-independence between train and test sets" — [reproducible.cs.princeton.edu](https://reproducible.cs.princeton.edu/)
- REFORMS 6a requires justifying that preprocessing "only use[s] information from the training dataset (and not the test dataset)" — [REFORMS](https://arxiv.org/html/2308.07832)

### Inferences
- **Project-specific pitfall checklist:**
  1. **Signature overlap:** if augmentation uses per-feature-group gain, bias or noise, then calibration and noise families are *seen*. Only geometry, spectral/rate, missingness or range families can then be called unseen.
  2. **Severity tuning on test families:** choosing augmentation σ by looking at held-out-family curves is selection on the test set. The σ choice must use validation families only.
  3. **Pooled test statistics:**
     - per-device re-standardization, test-batch BN, or quantile normalization fit on the test device's rows are all transductive;
     - this violates the per-row constraint, and with corruption applied to the whole device it directly "learns" the corruption;
     - per-row operations are fine (e.g., per-row ratio/magnitude features, clipping to *train-fold* quantiles).
  4. **Corruption applied before splitting:** corrupt only the outer test fold after the split. Generate training augmentation on the fly from training rows only.
  5. **Duplicate leakage through augmentation:** augmented copies of a row must stay in the same fold as their source (group by original row ID), including in inner CV. Otherwise inner CV is optimistic.
  6. **Shortcut interaction:** the column 65–265 class-dependent noise artifact means that "robust" models may just ignore or exploit that block. Report robustness with that block removed as a sensitivity analysis.
  7. **Feature selection** inside the corruption study must also be nested. Selecting features stable under corruption, using test families, is leakage.
  8. **Same-source corruption seeds:** confirmation must use seeds not used in screening. Otherwise the selected model may be tuned to specific noise draws.

### Gaps
- No HAR-specific study was found that quantifies inflation from transductive per-device normalization under corruption. The inference rests on general leakage and TTA literature.
- The full text of TTAB on batch size 1 was not checked; the single-sample claims come from the survey (arXiv 2310.20199).
