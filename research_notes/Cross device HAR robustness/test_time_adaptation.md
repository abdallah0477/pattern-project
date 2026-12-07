# Test-Time Adaptation (TTA) and Test-Time / Transductive Normalization for an Unseen Device (per-file, per-sample-timed inference)

Project context (from the assignment, not re-verified here): 2 training phones A and B, 561 precomputed tabular features, 6 HAR classes. Device A has a ~+12.5 additive offset on features 15-135 relative to B. Naive cross-device accuracy ~17%; per-device standardization gives 94.4%. The hidden test set is probably a new device with unknown offsets. Each test sample arrives as its own CSV (1.csv..N.csv); timing covers load-to-prediction for each file; accuracy dominates ranking. It is unclear whether statistics pooled across all test files are allowed.

Evidence quality legend: [Primary] = read from paper abstract/HTML; [Snippet] = from search-result summary of the primary source, full text not read; [Inference] = my reasoning, not from a source.

---

## Q1. How do the main TTA methods work (AdaBN, test-time BN stats, TENT, T3A, SHOT, MEMO, NOTE, single-sample approaches), and how do they do on sensor/HAR or tabular data?

### Takeaway
Nearly all mainstream TTA methods are deep-net methods that re-estimate normalization statistics from a batch or stream of unlabeled test data, and some also update a few parameters or the classifier head. For our case the useful core is "re-estimate the per-feature location (and scale) on target data", which is AdaBN applied to the input layer. On real HAR streams, plain test-batch statistics can do worse than no adaptation when the stream is temporally correlated or class-imbalanced: in NOTE's HARTH experiment, BN Stats got 68.6% error vs 62.6% for the unadapted source model. Methods that shrink test statistics toward the training statistics (NOTE's IABN, OFTTA's EDTN) are the robust variants.

### Cited Findings
- **AdaBN (Li et al., 2016/2017):** swaps source BN statistics for target-domain statistics in every BN layer. It adds no parameters and no optimization. The stated hypothesis is that label knowledge lives in the weights and domain knowledge lives in the BN statistics. In a pilot experiment, a linear SVM could almost perfectly tell which dataset a mini-batch's BN statistics came from. [Snippet] — [arXiv 1603.04779](https://arxiv.org/abs/1603.04779); [project page](https://www.icst.pku.edu.cn/struct/Projects/AdaBN.html)
- **Test-time BN statistics (Schneider et al., NeurIPS 2020):** replacing training-set BN statistics with statistics of the corrupted test images "consistently improves the robustness across 25 different popular computer vision models". ResNet-50 ImageNet-C mCE drops from 76.7% to 62.2%. The paper studies small batches: a single sample already helps ResNet-50/AugMix when combined with source statistics through a sample-size-dependent prior, and 32 samples are enough to beat the then state of the art. [Snippet] — [arXiv 2006.16971](https://arxiv.org/abs/2006.16971); [NeurIPS page](https://papers.nips.cc/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html)
- **Prediction-time BN (Nado et al., 2020):** a concurrent, closely related method reports 60.28% mCE on ImageNet-C. [Snippet] — [arXiv 2006.10963](https://ui.adsabs.harvard.edu/abs/2020arXiv200610963N/abstract)
- **TENT (Wang et al., ICLR 2021):** re-estimates normalization statistics and optimizes only the channel-wise affine (scale/shift) parameters, by minimizing prediction entropy online on each test batch. It is source-free and needs no change to training. [Primary abstract] — [arXiv 2006.10726](https://arxiv.org/abs/2006.10726)
- **T3A (Iwasawa & Matsuo, NeurIPS 2021):** back-propagation-free. It adjusts only the final linear layer by building per-class pseudo-prototypes from online unlabeled data and classifying by distance to them. The authors call the added inference cost negligible and argue that test-time SGD (as in TENT) can slow inference and fail catastrophically. It was tested on DomainBed image datasets, not sensor data. [Snippet] — [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2021/file/1415fe9fea0fa1e45dddcff5682239a0-Paper.pdf); [code](https://www.github.com/matsuolab/T3A)
- **SHOT (Liang, Hu, Feng, ICML 2020):** source-free domain adaptation. It freezes the source classifier and fine-tunes the feature encoder with information maximization plus self-supervised pseudo-labels (cleaned with target class prototypes). It is an offline method that needs the whole unlabeled target set and many optimization steps. [Snippet] — [PMLR](https://proceedings.mlr.press/v119/liang20a.html)
- **MEMO (Zhang, Levine, Finn):** single-test-point adaptation. It augments the one input many times and updates all model parameters to minimize the marginal entropy of the averaged prediction, gaining 1-8% over standard evaluation on ImageNet variants. The abstract does not discuss cost, but it needs one backward pass per test point. [Primary abstract] — [arXiv 2110.09506](https://arxiv.org/abs/2110.09506)
- **NOTE (Gong et al., NeurIPS 2022), the HAR-relevant paper:**
  - It argues that most TTA methods assume i.i.d. test samples and "fail dramatically" on temporally correlated streams. [Primary abstract] — [arXiv 2208.05117](https://arxiv.org/abs/2208.05117)
  - **IABN** computes per-instance statistics (as instance norm does) and soft-shrinks them toward the source BN statistics. An instance's deviation is kept only when it exceeds a margin set by the sampling spread, scaled by α (α = 4). As α → 0 it becomes IN; as α → ∞ it becomes BN. [Primary HTML] — [arXiv HTML v3](https://arxiv.org/html/2208.05117v3)
  - **PBRS** keeps a class-balanced reservoir memory of 64 samples, built from predicted labels, and adapts every 64 samples. [Primary HTML] — [arXiv HTML v3](https://arxiv.org/html/2208.05117v3)
  - **Real non-i.i.d. HAR streams, error %:**

    | Method | HARTH | ExtraSensory |
    |---|---|---|
    | Source | 62.6 | 50.2 |
    | BN Stats | 68.6 | 56.0 |
    | TENT | 64.1 | 56.0 |
    | PL | 64.8 | 56.0 |
    | CoTTA | 68.7 | 56.0 |
    | LAME | 61.0 | 50.7 |
    | NOTE | 51.0 | 45.4 |

    Plain test-batch BN statistics were worse than no adaptation on both datasets. [Primary HTML] — [arXiv HTML v3](https://arxiv.org/html/2208.05117v3)
  - The authors explain the failure this way: batch averaging "cancels out meaningful instance-wise variations under temporal correlation", and the batch can carry a biased p(y). [Primary HTML] — [arXiv HTML v3](https://arxiv.org/html/2208.05117v3)
- **OFTTA (IMWUT 2023), cross-person HAR, optimization-free:**
  - **EDTN** linearly interpolates between source BN statistics and test-batch statistics, with the test-batch weight decaying in deeper layers. A prototype classifier (support set of M = 25 features per class, entropy-filtered pseudo-labels, cosine similarity) replaces the linear head.
  - Batch sizes were 180 (UCI-HAR), 220 (OPPORTUNITY) and 1000 (UniMiB).
  - **Leave-one-out average accuracy:** ERM 74.71, BN adapt 76.53, T3A 76.55, TENT 76.87, SHOT 76.79, OFTTA 78.59. On UCI-HAR: ERM 86.28, BN adapt 89.04, TENT 89.94, OFTTA 91.26.
  - The authors say EDTN's cost is "negligible" (linear interpolation only).
  - [Primary HTML] — [arXiv HTML 2310.18562v2](https://arxiv.org/html/2310.18562v2)
- **Other HAR TTA work found:**
  - Cross-device HAR TTA is less studied than cross-person HAR. CODA (on-device adaptation, phone/watch datasets), PI-TTA (physics-informed, source-free) and a 2026 temporal-structure TTA paper are the related HAR works found. [Snippet] — [CODA arXiv 2403.14922](https://web3.arxiv.org/pdf/2403.14922); [PI-TTA arXiv 2604.25435](https://arxiv.org/pdf/2604.25435); [arXiv 2605.04617](https://arxiv.org/pdf/2605.04617)
- **Tabular TTA:**
  - FTAT (AAAI 2025) studies fully test-time adaptation for tabular data on six benchmarks. [Snippet] — [arXiv 2412.10871](https://arxiv.org/abs/2412.10871v1)
  - AdapTable targets label-distribution shift on TableShift datasets and notes that TableShift identifies label shift as a main cause of degradation on tabular data. [Snippet] — [arXiv 2407.10784](https://arxiv.org/html/2407.10784v4)
  - No dedicated tabular-TTA benchmark suite was found; TableShift is the closest. [Snippet] — same sources
- **Survey:** Liang, He & Tan (IJCV 2024) group TTA into test-time domain adaptation (offline, whole target set, e.g. SHOT), test-time batch adaptation (e.g. BN stats, MEMO), and online test-time adaptation (e.g. TENT, NOTE). [Primary abstract] — [arXiv 2303.15361](https://arxiv.org/abs/2303.15361)

### Inferences
- [Inference] Our shift is a known-structure additive offset on a feature block. Those are exactly the first-moment statistics that AdaBN/BN-stat methods correct. Our 94.4% per-device-standardization result is the input-layer equivalent of AdaBN with a perfectly i.i.d., full-domain target batch, which is an optimistic upper bound for TTA.
- [Inference] Entropy-based or parameter-updating methods (TENT, SHOT, MEMO) add cost and risk with little expected benefit over pure statistics re-estimation for a simple additive offset. Prototype methods (T3A) are cheap but depend on pseudo-labels being mostly right, which they won't be at 17% accuracy before normalization. Fixing location first is the priority.
- [Inference] The NOTE/OFTTA lesson carries over directly: blend the test estimate with the training prior (shrinkage) rather than trusting raw test statistics, especially early in a stream or when it may be sorted by class.

### Gaps
- No paper found that evaluates TTA specifically on the UCI-HAR 561-feature tabular representation across phones (OFTTA's UCI-HAR experiments use the raw-signal / deep-model setting; I did not verify which input representation).
- Exact SAR, MEMO and T3A numbers were not read from full tables.

---

## Q2. Is computing normalization statistics over the whole unlabeled test set a recognized, legitimate practice, and what are its risks?

### Takeaway
Yes, it is recognized: it is the "test-time domain adaptation" or transductive setting (AdaBN, SHOT, transductive BN), and test-batch statistics are standard in TTA papers. The literature also flags it as an extra-information advantage that needs explicit disclosure. Its main risks are label shift or class-imbalanced batches, temporal correlation, mixed domains in one batch, small batches, and hard hyperparameter or model selection. Whether it is allowed is a rules question for the grader, not a technical one.

### Cited Findings
- **Recognized setting:** the TTA survey defines a test-time domain adaptation category in which the whole unlabeled target set is used, as opposed to batch and online settings. [Primary abstract] — [arXiv 2303.15361](https://arxiv.org/abs/2303.15361)
- **Legitimacy concern:** in meta-learning, Bronskill et al. (TaskNorm, ICML 2020) identify issues with transductive BN as used in well-known algorithms and provide best practices "that will allow fair comparison". A follow-up (MetaNorm, ICLR 2021) states that transductive BN "uses extra information for multiple test samples" compared with non-transductive BN, which makes it less practical. [Snippet] — [TaskNorm PMLR](https://proceedings.mlr.press/v119/bronskill20a.html); [MetaNorm ICLR 2021](https://isis-data.science.uva.nl/cgmsnoek/pub/du-metanorm-iclr2021.pdf)
- **Risk: temporal correlation and biased p(y).** Test-batch statistics degraded HAR accuracy below no adaptation (HARTH error 68.6% vs 62.6%). [Primary HTML] — [NOTE](https://arxiv.org/html/2208.05117v3)
- **Risk: "wild" conditions.** SAR (Niu et al., ICLR 2023) finds BN is a key obstacle under mixed shifts, batch size 1, and online imbalanced label shift, because BN mean and variance estimates become biased. Batch-agnostic norms (group or layer norm) are more stable. [Snippet] — [arXiv 2302.12400](https://arxiv.org/abs/2302.12400v1); [code](https://github.com/mr-eggplant/sar)
- **Risk: failure modes compound.** A follow-up by the same group says TTA "may fail to improve or even harm" performance under mixed shifts, small batches and imbalanced label shift. [Snippet] — [arXiv 2509.04977](https://arxiv.org/html/2509.04977v1)
- **Risk: hyperparameter selection and model dependence.** "On Pitfalls of TTA" (ICML 2023, TTAB benchmark) finds hyperparameter and model selection "exceedingly difficult due to online batch dependency". TTA's benefit varies greatly with the base model, and augmentation practices that help OOD generalization can hurt TTA. [Snippet] — [PMLR](https://proceedings.mlr.press/v202/zhao23d.html); [code](https://github.com/LINs-lab/ttab)
- **Risk: label shift on tabular data.** TableShift and AdapTable identify label-distribution shift as a primary cause of tabular degradation. [Snippet] — [AdapTable](https://arxiv.org/html/2407.10784v4)

### Inferences
- [Inference] **Class mix confounds the offset estimate.** The per-feature test mean equals device offset plus the class-mixture-weighted class means. If the hidden set's class proportions differ from training (e.g. mostly "walking"), a pooled mean partly absorbs class signal into the "offset" and subtracting it shifts some classes toward others. A pooled median is somewhat more robust. A better estimate is the class-mix-aware version: estimate the offset as the shift that best aligns test points to the training class-conditional mixture (EM over offset and p(y)). That costs more but stays cheap for one offset vector.
- [Inference] **Mixed devices.** If the hidden set mixes several devices, one pooled mean is wrong for all of them. Clustering test files on the offset block first (e.g. 1-D k-means on the block mean) can recover per-device groups. With 6 classes and unknown devices, this is speculative.
- [Inference] **Small N.** The per-feature standard error of the mean is about σ/√N. With N around 30 the location estimate is likely adequate for a 12.5-unit offset if within-class σ is small relative to 12.5. This should be checked empirically by subsampling device A/B data.
- [Inference] **Rules and leakage.** Using unlabeled test features, never labels, is not label leakage. It does violate a strict "each prediction depends only on its own file" reading, and a grader could see it as using information beyond the timed sample. Get explicit permission, or ship it as an opt-in mode with the default being per-sample.

### Gaps
- I did not fetch a primary statement of Vapnik's transductive-inference principle; it is well known but uncited here.
- No source found on how course or competition graders treat transductive normalization; this needs to be asked of the instructor.

---

## Q3. Online / streaming alternatives: running mean/median, EMA, robust estimators. Are they fair under per-sample timing?

### Takeaway
Online statistics updated as files arrive are an established TTA mode (online TTA: TENT, NOTE, OFTTA). An O(d) running-mean or EMA update per file adds microseconds, so the timing cost is negligible. Fairness is the same rules question as Q2, in a milder form, because each prediction uses only past files. Estimates are poor for the first files and are biased if the files are ordered by class. Shrinkage toward the training prior and class-balanced memory (as in NOTE/OFTTA) are the documented mitigations.

### Cited Findings
- **Online TTA is a standard category** (TENT updates online per batch; NOTE adapts every 64 samples from a reservoir). [Primary] — [TENT](https://arxiv.org/abs/2006.10726); [NOTE](https://arxiv.org/html/2208.05117v3)
- **Shrinkage handles small samples.** Schneider et al. combine source and target statistics with a sample-size-dependent weighting, which made even a single sample helpful for some models. [Snippet] — [arXiv 2006.16971](https://arxiv.org/abs/2006.16971)
- **Interpolation is cheap.** OFTTA's EDTN is a fixed linear interpolation between source and test statistics, with "negligible" added inference cost. [Primary HTML] — [OFTTA](https://arxiv.org/html/2310.18562v2)
- **Class-balanced memory.** PBRS keeps a class-balanced reservoir chosen by predicted label, to approximate an i.i.d. stream from a temporally correlated one. [Primary HTML] — [NOTE](https://arxiv.org/html/2208.05117v3)

### Inferences
- [Inference] **Implementation detail.** If the grader runs `infer.py` once per file as a separate process, the running state must be saved to a small file (e.g. `.npy`) between calls. That I/O happens inside the timed window, though it is tiny. If one process loops over files, keep the state in memory. Which one applies is unknown.
- [Inference] **Suggested estimator.** Estimate the offset on block 15-135 as `μ_t = (n0·μ_prior + Σ x_i)/(n0 + n)`, with `μ_prior` = training mean and n0 around 5-20 pseudo-counts, which is Bayesian shrinkage like Schneider/IABN. Use a running median or trimmed mean (e.g. a P² quantile estimator or a small buffer) for robustness to outliers.
- [Inference] **Order dependence.** Results depend on file order (1.csv..N.csv). If the files are grouped by class, early predictions will be biased. Possible mitigations: (a) update the stats only with the offset-invariant part, (b) cap each file's influence, or (c) use a two-pass mode if allowed: first pass computes stats with no prediction, second pass predicts. Option (c) is just the transductive mode.
- [Inference] EMA is designed for drifting distributions. A single new device has a stationary offset, so a cumulative (shrunk) mean is preferable to an EMA.

### Gaps
- No source evaluates the running-mean versus pooled-mean gap on N-sample one-per-file HAR protocols; this has to be measured by simulation on A and B.

---

## Q4. Single-sample methods that need no test statistics: instance normalization, invariant features, offset augmentation

### Takeaway
These are the safest options because they are rule-compliant under any reading. If the device offset is roughly constant across features 15-135, per-sample within-block centering (instance normalization over the block) removes it exactly from one sample. More generally, training with random block offsets, or classifying on offset-invariant features, gives robustness without test statistics. Within-block centering throws away the block's absolute level, which may itself carry class information, so the accuracy cost must be measured.

### Cited Findings
- **Instance and layer norm are the single-sample endpoint.** NOTE's IABN reduces to instance normalization as α → 0, which normalizes each sample by its own statistics and needs no batch. [Primary HTML] — [NOTE](https://arxiv.org/html/2208.05117v3)
- **Batch-agnostic norms are more stable.** SAR finds group or layer norm models more stable than BN models under batch size 1 and label shift. [Snippet] — [SAR](https://arxiv.org/abs/2302.12400v1)
- **MEMO works on a single test point** via augmentation plus entropy, but needs a gradient step per sample. [Primary abstract] — [MEMO](https://arxiv.org/abs/2110.09506)
- **Augmentation can backfire.** TTAB warns that augmentations that improve OOD generalization can hurt later TTA, so augmentation and TTA choices interact. [Snippet] — [TTAB](https://proceedings.mlr.press/v202/zhao23d.html)

### Inferences
- [Inference] **Within-block centering.** For each sample, subtract the mean (or median) of its own features 15-135 from those features. This is exactly invariant to an additive constant shared across the block.
  - It is not invariant if offsets differ per feature. The assignment says "~+12.5", so first check the per-feature A−B mean differences: if their spread is small relative to 12.5, centering works.
  - If the block holds several sub-blocks (e.g. different sensor axes or statistics) with different offsets, center each sub-block separately.
- [Inference] **Offset augmentation.** During training, add random constants (e.g. uniform in [-25, 25], per block or sub-block) to the shift-prone features so the model learns invariance. This is cheap at inference with zero extra cost. It is less exact than centering, and tree models may still split on absolute levels.
- [Inference] **Hybrid.** Center within the block for single-sample robustness, then optionally apply transductive or online per-feature standardization on top when allowed. The two compose.
- [Inference] **Validation protocol.** Train on B and test on A, and the reverse, with A shifted by random synthetic offsets, to simulate an unseen device. Report both the per-sample and the transductive variant.

### Gaps
- Whether the hidden device's shift has the same structure (additive, same feature block) as A versus B is unknown. Multiplicative (gain) shifts would also need per-sample scale normalization, which within-block centering does not remove.

---

## Q5. Recommended safe default, optional transductive mode, and automatic shift detection

### Takeaway
Default to a per-sample, statistics-free pipeline: within-block centering plus offset-augmented training plus standard training-set scaling. Offer an opt-in transductive or online mode that standardizes per device using shrunk test statistics (as in AdaBN/IABN). Gate any adaptation with a cheap per-block Mahalanobis or z-score shift detector, so in-distribution devices are left untouched.

### Cited Findings
- **Mahalanobis OOD scoring (Lee et al., NeurIPS 2018):** fit class-conditional Gaussians with a shared covariance to the features, and use the Mahalanobis distance to the closest class as the score. It is simple, SOTA at the time, and robust with small or noisy training sets. [Snippet] — [arXiv 1807.03888](https://arxiv.org/abs/1807.03888v2)
- **BN statistics identify domains.** A linear classifier on batch statistics almost perfectly identified the source dataset (AdaBN pilot), so domain shift shows up strongly in first and second moments. [Snippet] — [AdaBN](https://arxiv.org/abs/1603.04779)
- **Shrinkage between source and target statistics** is the shared robust design in Schneider et al., IABN and EDTN. [Snippet/Primary] — [Schneider](https://arxiv.org/abs/2006.16971); [NOTE](https://arxiv.org/html/2208.05117v3); [OFTTA](https://arxiv.org/html/2310.18562v2)
- **Naive test-batch statistics can be worse than none** on real HAR streams. [Primary HTML] — [NOTE](https://arxiv.org/html/2208.05117v3)

### Inferences
- [Inference] **Safe default (per-sample, rule-proof, O(d)):**
  1. Within-block centering of features 15-135 (or per sub-block).
  2. Global training scaler.
  3. Classifier trained on A and B with random block-offset augmentation.
  4. Optional: per-sample check of the class-conditional Mahalanobis distance to the training classes.
- [Inference] **Shift detector (per block, per sample):**
  - Compute z = (block mean of x − training block mean) / training SD of block means. Or compute the minimum class-conditional Mahalanobis distance on the block, with a threshold set from the 99th percentile of training values.
  - A 12.5 offset should give a very large z compared with the A/B within-device spread. That is checkable on our data.
  - In transductive or online mode, average the z-scores over files. The mean z has a standard error of roughly 1/√N, which makes detection reliable once a few files have been seen.
- [Inference] **Optional transductive or online mode (flag in infer.py, off by default):**
  - If the detector fires, estimate the per-feature target location with a median or trimmed mean (pooled over all files if allowed, otherwise running), shrunk toward the training mean with pseudo-count n0, and subtract the difference from the training mean.
  - Optionally re-estimate scale only if N is large, for example 50 or more (my threshold, not validated).
  - Guard against class imbalance by checking the predicted-class histogram. If it is extremely skewed, fall back to the per-sample default or a class-balanced (PBRS-style) estimate.
- [Inference] **Avoid by default:** TENT, SHOT and MEMO. They add gradient steps (slower per sample), have hard-to-tune hyperparameters (TTAB), and give little expected gain over first-moment correction for an additive offset.
- [Inference] **Ask the instructor** whether pooled test statistics are allowed. Until then, the per-sample default should be the primary submission.

### Gaps
- The detector thresholds and pseudo-count n0 have not been validated on our data; they need cross-device simulation.
- I did not find sources that test Mahalanobis-based shift gating specifically for cross-device HAR.
