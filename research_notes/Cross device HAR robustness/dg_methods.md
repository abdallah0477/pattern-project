# Domain Generalization Methods for Cross-Device HAR on Tabular 561-dim Features (2 source domains)

Project context (given by coordinator, not re-verified here): devices A (3604 rows) and B (3605 rows), 561 precomputed features, 6 balanced classes. Cols 15-135 (121 features) carry a ~+12.5 additive offset on A vs B, same scale, same across classes. Heavy tails. StandardScaler+LogReg: within-device CV 93.6%, naive A->B 16.6%, per-device standardization A->B 94.4%, dropping block 15-135 94.3%. The hidden test set is likely a new device, and samples are classified one at a time (one CSV each).

## Q1. Which DG methods work with few source domains (CORAL, DANN, IRM, GroupDRO, MMD, MixStyle, domain-specific BN, feature augmentation, domain randomization)?

### Takeaway
Benchmarks keep finding that well-tuned ERM is hard to beat, and HAR-specific benchmarks show no method winning consistently. Methods that learn invariance from domain labels (IRM, DANN, GroupDRO, MMD/CORAL) have only one domain pair to contrast here, so they can only learn the A-vs-B difference. They cannot learn shifts on other feature blocks. Data augmentation that simulates devices (random per-block offsets and gains) is the only family here that encodes the expected unknown shift directly. Methods that need test-batch statistics (AdaBN, Tent, per-device standardization) conflict with single-sample inference.

### Cited Findings
- DomainBed: with consistent architectures, datasets and model selection, "no algorithm included in DomainBed outperforms ERM by more than one point." Model selection has a significant effect and should count as part of the method. — [Gulrajani & Lopez-Paz, ICLR 2021, arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
- ERM++ is an improved ERM baseline that reportedly outperforms SOTA DG methods on DomainBed. — [Teterwak et al., arXiv 2304.01973](https://arxiv.org/html/2304.01973v4)
- HAROOD (sensor HAR OOD benchmark) implements 16 methods (ERM, Mixup, DDLearn, DANN, CORAL, MMD, VREx, LAG, MLDG, RSC, GroupDRO, ANDMask, Fish, Fishr, URM, ERM++) with CNN and Transformer backbones. Findings:
  - No single method wins across tasks.
  - ERM is best on cross-position.
  - CORAL is best on cross-person DSADS.
  - MLDG and DANN often underperform.
  - The authors call CORAL, Fish and Fishr "safer choices."
  - Despite mentioning cross-device in the introduction, the experiments do not include a cross-device scenario (scenarios: cross-person, cross-position, cross-dataset, cross-time).
  - Oracle model selection beats training-domain validation by ~2 pp.
  - Source: [HAROOD, arXiv 2512.10807](https://arxiv.org/html/2512.10807v2)
- Adaimi & Thomaz (UT Austin) evaluate up to 28 DG methods for HAR and report that current DG algorithms have limited ability to make models generalize. This comes from a search snippet; the full PDF was too large to fetch. — [Adaimi & Thomaz tech report](https://users.ece.utexas.edu/~ethomaz/papers/tr3.pdf)
- IRM theory: in the linear case, IRM can fail to recover the invariant predictor when the number of training environments E is ≤ the dimension of the non-invariant (environmental) features. The authors also note that the IRM solution "more often, fails" under simple conditions. — [Rosenfeld, Ravikumar, Risteski, ICLR 2021, arXiv 2010.05761](https://arxiv.org/abs/2010.05761)
- Follow-up work says IRM needs "a prohibitively large number of training environments—linear in the dimension of the spurious feature space." — [Chen, Rosenfeld, Sellke, arXiv 2106.09913](https://arxiv.org/pdf/2106.09913.pdf)
- Deep CORAL adds a differentiable loss that penalizes the difference between source and target feature covariances. — [Sun & Saenko, arXiv 1607.01719](https://arxiv.org/abs/1607.01719); the linear CORAL and the deep extension are covered together in [Sun, Feng, Saenko, arXiv 1612.01939](https://arxiv.org/abs/1612.01939)
- MixStyle mixes instance-level feature statistics (mean/std) between training samples inside the network to synthesize new "styles." It is designed to plug into mini-batch training. — [Zhou et al., ICLR 2021, arXiv 2104.02008](https://arxiv.org/abs/2104.02008)
- DANN-style training uses a gradient reversal layer so the feature extractor learns features a domain classifier cannot exploit. — described in [arXiv 2011.10615](https://arxiv.org/pdf/2011.10615) (the original DANN paper is Ganin et al., JMLR 2016; I did not fetch it this session)
- AdaBN re-estimates BatchNorm statistics on target data ([Li et al., arXiv 1603.04779](https://arxiv.org/pdf/1603.04779)). Tent goes further: it re-estimates normalization statistics and optimizes the BN affine parameters with entropy minimization online on each test batch ([Wang et al., ICLR 2021, arXiv 2006.10726](https://arxiv.org/pdf/2006.10726)). Test-time BN work finds that preserving cross-instance (batch) statistics is crucial for BN test-time adaptation ([Yang et al., arXiv 2205.10210](https://arxiv.org/pdf/2205.10210)).
- In HAR, "Domain Alignment Batch Normalization" aligns per-subject feature distributions in hidden layers. — [Mazankiewicz et al., IMWUT 2020, as summarized in Ye et al. review arXiv 2403.15422](https://arxiv.org/pdf/2403.15422)
- DG survey taxonomy: data manipulation (augmentation/generation), representation learning (invariance/alignment, disentanglement), and learning strategy (ensembles, meta-learning, etc.). — [Wang et al., "Generalizing to Unseen Domains", TKDE 2023, arXiv 2103.03097](https://arxiv.org/abs/2103.03097v7)
- Um et al. introduced sensor augmentations for wearables:
  - scaling: multiply a window by a random scalar
  - magnitude warping: multiply by a smooth curve around 1
  - jitter: additive noise, which simulates additive sensor noise
  - Appropriate augmentation raised accuracy from 77.54% to 86.88% on their Parkinson's task.
  - They warn that scaling can change labels when classes differ by motion intensity.
  - Source: [Um et al., ICMI 2017, arXiv 1706.00527](https://arxiv.org/abs/1706.00527)
- Bento et al. 2022: deep models beat handcrafted-feature models in-distribution, but "the situation is reversed as the distance from the training distribution increases." A 2023 follow-up by the same group found Mixup and SAM were the best regularizers for deep models but still could not match handcrafted-feature models OOD. — [Bento et al., Sensors 22(19):7324, PMC9572241](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9572241/) (the abstract and follow-up claims come from search snippets; the full text was blocked by a captcha)

### Inferences (my assessment for this setting; not directly from the sources)
Fit ratings: ++ strong, + useful, 0 neutral, - poor.

- **Feature-space domain randomization / device-simulation augmentation (++).** This targets the stated threat directly: unknown additive offsets and gains on unknown feature blocks.
  - Implementation (numpy, no model change), for each training row:
    1. With probability p (e.g. 0.5), pick 1-3 contiguous feature blocks (random start, length 20-150) or semantically defined groups.
    2. Add offset `delta ~ U(-c, c) * feature_std_block`. Choose c so it covers the observed shift: 12.5 raw units, which should be expressed relative to each feature's std.
    3. Multiply by a gain `g ~ LogUniform(0.7, 1.4)`.
    4. Optionally add jitter `N(0, 0.05*std)`.
  - Train LogReg/MLP/GBM on the original plus K augmented copies, regenerating them each epoch for an MLP.
  - Cost: training only; inference is unchanged.
  - Caveat: per Um et al., gain on intensity features can change labels (e.g. sitting vs. walking energy). Keep gain ranges moderate and validate per class.
- **ERM + strong regularization + good model selection (+).** This is the baseline any method must beat, per DomainBed and HAROOD. Use L2-regularized LogReg/linear SVM or a small MLP, choosing hyperparameters by cross-domain validation (train A, validate B, and vice versa).
- **CORAL / Deep CORAL, MMD (0 to +).** With 2 domains these align A and B only. Linear CORAL as a fixed preprocessing step needs target covariance, which a single test sample cannot provide. As a training regularizer (an MLP with a CORAL loss between the A and B hidden batches), it learns to ignore the 15-135 block offset, which augmentation or dropping already handles. It gives no guarantee for other blocks. HAROOD calls CORAL "safer," but that comes from HAR raw-signal benchmarks, not tabular features.
- **DANN (-).** It often underperforms in HAROOD and needs adversarial tuning. With 2 domains it learns only the A/B direction.
- **IRM / VREx (-).** E=2 environments is far below the spurious dimension (121 shifted features alone), so the Rosenfeld et al. failure regime applies.
- **GroupDRO (0).** Groups would be device × class. It optimizes worst-group loss on A and B but gives no protection against unseen shift directions. GroupDRO was not fetched this session (Sagawa et al., arXiv 1911.08731, from memory).
- **MixStyle (0 to +, adapted).** On tabular data an analogous version could mix per-sample block statistics: compute the mean and std of each feature block per row, then interpolate them between two random rows from different devices. That is a learned form of the offset/gain augmentation above. Plain random offsets are simpler and probably equivalent.
- **Domain-specific BN / AdaBN / Tent / per-device standardization (- under the single-sample constraint).**
  - All of them need a batch of target samples from the same device.
  - Per-device standardization gives 94.4% A->B, but it is only usable if the test pipeline may gather all test CSVs first (transductive). Whether the competition rules allow that is unverified.
  - If allowed, per-device z-scoring (ideally median/IQR) is the single most effective fix observed in the project's own data.
- **Ensembles across preprocessing variants (+).** Combine predictions from models trained on (a) block-dropped features, (b) augmented raw features, and (c) offset-invariant engineered features (Q2). This hedges against the unknown shift. Inference cost is a few dot products.

### Gaps
- No source found that benchmarks DG methods specifically on cross-device HAR with precomputed tabular features. HAROOD excludes cross-device experiments.
- The Adaimi & Thomaz numbers could not be read (the PDF was too large).
- The Bento et al. full text was blocked, so only the abstract-level claims are available.

## Q2. Offset/gain-invariant feature engineering (instance normalization, within-group centering, ratios/differences, ranks, robust scaling, clipping)

### Takeaway
Per-feature monotone transforms fit on training data (StandardScaler, RobustScaler, QuantileTransformer, rank) do not remove a test-time additive offset. The offset passes straight through the frozen transform, and these transforms only change how badly heavy tails hurt. What removes an offset for a single sample is a transform computed within the row: differences between features in the same affected block, or subtracting the row's own block mean. Ratios within a block remove a pure gain. These are exact only if the offset or gain is shared across the block's features. Clipping/winsorizing limits the damage but does not cancel the shift.

### Cited Findings
- MixStyle's premise: domain "style" lives in instance-level feature statistics (per-instance mean/std), so normalizing or perturbing those statistics targets domain shift. — [Zhou et al., arXiv 2104.02008](https://arxiv.org/abs/2104.02008)
- Stisen et al. attribute device heterogeneity mainly to:
  - sensor biases (poor sensor quality or device damage)
  - sampling-rate heterogeneity (factory settings)
  - sampling-rate instability (I/O load)
  - Source: [Ye et al. review summarizing Stisen et al., arXiv 2403.15422](https://arxiv.org/pdf/2403.15422) and [Stisen et al., SenSys 2015, DOI 10.1145/2809695.2809718](https://www.doi.org/10.1145/2809695.2809718)
- Handcrafted features generalized better OOD than deep representations in accelerometer HAR. — [Bento et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9572241/)

### Inferences (math and implementation; my reasoning, not from sources)
- **Why scalers fail.** With x_test = x + b on a block, any per-feature transform f fit on training data gives f(x+b) ≠ f(x). Quantile/rank transforms saturate at 0/1 (or ±5.2 for normal output in sklearn's QuantileTransformer), so they bound the shift's effect but do not undo it. A +12.5 offset that puts all of device A beyond B's range would map every A row to the extreme quantile. That is likely the mechanism behind the 16.6% naive A->B result.
- **Within-row block centering (exact for a shared additive offset).** For a feature group G (e.g. cols 15-135, or each semantic group), replace x_G with x_G − mean(x_G) per row, plus optionally x_G / std(x_G) per row for gain invariance.
  - Cost: O(561) per sample, which works for single-sample inference.
  - Information loss: the block's absolute level, one degree of freedom per block.
  - Risk: if the offset is not uniform across the block's columns, the result is only approximately invariant. Check this with `(XA[:,15:136].mean(0) - XB[:,15:136].mean(0)).std()`.
- **Unknown blocks on a new device.** Apply the centering to every plausible group, using contiguous blocks or the UCI-style signal groups if column semantics are known. Keep both the raw and the centered versions only in models that also see offset augmentation; otherwise the raw version reintroduces the vulnerability.
- **Pairwise differences / ratios** within a block (e.g. max−min, quantile ranges, x_i − x_j) cancel a shared offset. Ratios cancel a shared gain but are unstable near 0, which matters with heavy tails.
- **Robust scaling + clipping.** Fit RobustScaler (median/IQR) on pooled A+B, then clip to e.g. [-5, 5] or apply `np.tanh(x/5)*5`. This reduces the influence of the heavy tails (~80% of rows have some |robust z|>10) and bounds the damage from any one shifted feature in a linear model. It is not a fix by itself.
- **Per-sample (instance) normalization across all 561 features (-).** The features have heterogeneous units, so one row-wide mean/std mixes unrelated quantities. A shift on one block changes the normalization of all the others. Normalizing within groups is preferable.

### Gaps
- No published source found that evaluates within-row group centering on precomputed HAR feature vectors specifically. This is an engineering inference to validate empirically.
- The mapping of cols 15-135 to physical signals was not verified this session.

## Q3. Detecting and handling shift-sensitive features (adversarial validation, domain classifier; drop vs. correct)

### Takeaway
Adversarial validation (train a classifier to predict the device, then read its feature importances) is the standard way to find features that reveal the device. Uber's version drops the top-importance features one at a time. It only finds features that differ between the domains you have (A vs B), so it will flag cols 15-135 but cannot predict which blocks a new device will shift.

### Cited Findings
- Uber MaLTA:
  - trains a binary classifier to separate train from test data
  - uses its feature importances to filter the most inconsistently distributed features sequentially
  - uses its propensity scores to reweight training samples
  - Source: [Pan et al., arXiv 2004.03045](https://arxiv.org/abs/2004.03045)
- The same adversarial-validation workflow is used against dataset shift in credit scoring, where the classifier's output is treated as P(sample from test). — [arXiv 2112.10078](https://arxiv.org/pdf/2112.10078)
- No standard threshold exists for how many features to remove; the dropping step is heuristic. (This is the search tool's summary of the above sources, not a direct quote.) — [Pan et al.](https://arxiv.org/abs/2004.03045)

### Inferences
- **Recipe for this project.**
  1. Fit `LogisticRegression(penalty='l1')` or `HistGradientBoostingClassifier` to predict the device (A vs B), with 5-fold CV AUC.
  2. Rank features by |coef| or permutation importance.
  3. Iteratively drop, or block-center, the top features until device AUC falls near 0.5.
  4. Track activity accuracy A->B and B->A at each step.
  - Expected result: cols 15-135 dominate, consistent with the project's measured 94.3% after dropping.
- **To check for class-conditional shift**, run the device classifier within each class.
- **Drop vs. correct.**
  - Dropping is safe for known shifted blocks.
  - Correcting with within-row centering keeps the block's discriminative shape information.
  - Correcting with per-device mean subtraction needs device batches, so it is not single-sample.
  - Because the test device's shifted blocks are unknown, detection-and-drop on A/B should be combined with augmentation (Q1) and invariant features (Q2).
- **Test-time monitoring.** On each test CSV, compute per-block robust z-scores against the training medians/IQR. Flag blocks where all features have |z| above a threshold in the same direction, then fall back to a model trained without those blocks. This is a cheap "detect at inference" option that works on single samples. It needs a small bank of block-dropped models, or a single model trained with random block dropout (a feature-level analogue of dropout).

### Gaps
- No HAR-specific paper found that uses adversarial validation for device-shift feature selection.

## Q4. Evidence from cross-device / cross-position / cross-user HAR literature

### Takeaway
Device heterogeneity measurably hurts HAR (Stisen et al., 36 devices, 13 models, 4 manufacturers). Handcrafted features generalize OOD better than deep representations. Fancy DG algorithms give inconsistent gains over ERM on HAR benchmarks. Documented cross-device mitigations are mostly clustering of similar devices, normalization, and adaptation that needs target data.

### Cited Findings
- Stisen et al. (SenSys 2015) studied 36 smartphones/smartwatches covering 13 models from 4 manufacturers. They found that sensor and sensor-handling heterogeneity impairs HAR significantly, with impairment varying across devices and recognition techniques. They proposed a clustering-based mitigation for large-scale deployment, and released the Heterogeneity HAR dataset (UCI). — [Stisen et al., DOI 10.1145/2809695.2809718](https://www.doi.org/10.1145/2809695.2809718); [Univ. Münster record](https://cris-portal.uni-muenster.de/portal/en/publication/19827961)
- The Stisen mitigation groups similar devices (kNN clustering) and trains a classifier per cluster. — [Ye et al. review, arXiv 2403.15422](https://arxiv.org/pdf/2403.15422)
- The generalizable-HAR survey taxonomy has a Cross-Device branch (XHAR, ColloSSL, HyperHAR, UniMTS) alongside cross-position and cross-activity. — [arXiv 2508.12213](https://arxiv.org/html/2508.12213v1)
- A domain-adaptation survey for IMU HAR attributes shift partly to placement and to manufacturer differences in data acquisition. — [Chakma et al., arXiv 2304.06489](https://arxiv.org/pdf/2304.06489v1.pdf)
- HAROOD: ERM is best for cross-position, CORAL for cross-person on DSADS, URM on UCI-HAR, and backbone choice reorders the methods. — [arXiv 2512.10807](https://arxiv.org/html/2512.10807v2)
- Handcrafted features beat deep features as the distance from the training distribution grows. — [Bento et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9572241/)

### Inferences
- The project's setting (precomputed handcrafted features plus a linear model) is already the configuration that Bento et al. found more OOD-robust. Effort is better spent on preprocessing and augmentation than on deep DG algorithms.
- Stisen's clustering mitigation needs many devices and is not applicable with 2.

### Gaps
- I did not read the Stisen full text this session, so its specific numbers (e.g. accuracy drops per device) are not included.
- Whether the Stisen heterogeneity manifests as additive offsets in feature space was not verified.

## Q5. Evaluation protocols (leave-one-domain-out, synthetic shift stress tests)

### Takeaway
Use leave-one-domain-out (A->B and B->A) with model selection done without peeking at the held-out domain, and report both directions. DomainBed and HAROOD show that model selection alone moves results by ~1-2 pp. Since LODO with 2 domains cannot test unseen shift types, add synthetic stress tests that inject random offsets and gains into random feature blocks of the held-out device.

### Cited Findings
- DomainBed defines three model-selection criteria (training-domain validation, leave-one-domain-out validation, test-domain oracle). It argues that a DG method without a model-selection strategy is incomplete. — [Gulrajani & Lopez-Paz, arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
- HAROOD: oracle selection is ~2 pp better than training-domain validation, and oracle numbers are optimistic. — [arXiv 2512.10807](https://arxiv.org/html/2512.10807v2)
- The Uber paper notes that feature removals should be validated against a holdout. — [Pan et al., arXiv 2004.03045](https://arxiv.org/abs/2004.03045)

### Inferences (proposed protocol)
1. **LODO.** Train on A and test on B, then the reverse; report the mean and the minimum. Choose hyperparameters with within-source CV, or with the other direction, but never on the test direction you report.
2. **Stress test.** For each held-out device, generate S=50 corrupted copies. In each copy, pick k ∈ {1,2,3} random blocks (contiguous, length 20-150, or semantic groups) and apply offset `b ~ U(-3,3)·IQR_j` and/or gain `g ~ LogU(0.5,2)`. Report accuracy as mean, 5th percentile and worst case.
3. **Avoid leaking the augmentation.** Make the stress-test blocks and magnitudes differ from those used in training augmentation, for example disjoint random seeds and a wider magnitude range. Otherwise the test rewards memorizing the augmentation.
4. **Report device-classifier AUC** after preprocessing as a diagnostic. Closer to 0.5 means more device-invariant.
5. **Measure single-sample inference.** Process rows one at a time with no batch statistics, so the pipeline matches the deployment constraint.

### Gaps
- No published standard for synthetic offset/gain stress tests on tabular HAR features was found. The protocol above is my proposal.
