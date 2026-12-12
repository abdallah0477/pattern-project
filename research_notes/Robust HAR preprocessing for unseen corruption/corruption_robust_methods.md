# Corruption-robust methods for classifiers on precomputed sensor feature vectors (per-row, unseen corruptions)

Context: pipeline = per-row window standardization -> StandardScaler -> clip -> RBF-SVM / XGBoost ensemble; 360 features, 6 classes, ~7k training rows; nothing fitted on test data, each test row processed alone.

Overall caveat: most of the evidence below comes from images, raw time series, or generic tabular data. I found almost nothing that tests defenses on precomputed HAR feature vectors (UCI-HAR-style 561/360 features) against held-out corruption families. Claims about transfer to this pipeline are mostly inferences, and they are marked that way.

## Q1. Input-side defenses per row (robust scaling, outlier flag-and-repair, DAE, manifold projection, redundancy)

### Takeaway
"Clean the row back to the training distribution, then classify with the unchanged model" has strong support for raw sensor signals. The convolutional DAE in Centaur roughly doubles accuracy under Gaussian noise. For feature vectors, the equivalent is "flag cells outside the training range, set them to missing, then impute from correlated features or route to missing-aware models". Imputation theory (Josse et al.; Le Morvan et al.) supports impute-then-predict as a sound approach. No paper I found evaluates this on HAR feature vectors with unseen corruption types.

### Cited Findings
- Centaur (HAR, PAMAP2/OPPORTUNITY) uses a convolutional denoising autoencoder as a separate cleaning module in front of a HAR model trained only on clean data. The DAE is trained to reconstruct clean signals from four corruption modes: Gaussian noise on all channels, missing runs per channel, missing runs per sensor, and noise plus missing. At inference the corruption process is bypassed. — [Centaur, arXiv 2303.04636](https://arxiv.org/html/2303.04636)
- Centaur cleaning benchmark, OPPORTUNITY, Gaussian noise sigma=0.2: corrupted input gives 44.86% accuracy, after conv-DAE cleaning 87.23% (VRAE 85.63%, DAAE 83.98%). For the highest level of consecutive missing data: conv-DAE 88.68%, mean filling 86.77%, linear interpolation 60.02%. — [Centaur](https://arxiv.org/html/2303.04636)
- Centaur end-to-end: the DAE was trained at a fixed level (sigma=0.1) and tested at several levels. On PAMAP2 at sigma=0.2, Centaur got 69.52% against about 25% for the UniTS and SADeepSense baselines. The abstract reports 11.59–17.52% higher accuracy than robust fusion baselines, with the largest gains under consecutive missing data in multiple channels. Note that the microbenchmarks assumed matched train and test corruption levels. — [Centaur](https://arxiv.org/html/2303.04636)
- ROBUSTTS (MERL) states that a standard DAE "is not applicable if the noise at test time is unknown". It instead cleans time series so they match the training distribution, which lets a pre-trained classifier be used unchanged. — [MERL TR2023-021](https://merl.com/publications/docs/TR2023-021.pdf)
- A DAE used for single imputation had the smallest error across all ranges of initial data corruption (Abiri & Linse 2020). — [arXiv 2004.02584](https://arxiv.org/pdf/2004.02584)
- Theory for impute-then-predict: Josse et al. prove that constant or mean imputation before learning is consistent when missingness is not informative, and that test-time multiple imputation is also consistent. For trees they recommend missing-incorporated-in-attribute. — [Josse et al., arXiv 1902.06931](https://pdf.arxiv.org/pdf/1902.06931)
- Le Morvan et al. (NeurIPS 2021): impute-then-regress procedures are Bayes optimal for all missing-data mechanisms and almost all imputation functions, given a sufficiently flexible downstream learner. They also propose learning the imputation and the regressor jointly (NeuMiss). — [NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/file/5fe8fdc79ce292c39c5f209d734b7206-Paper.pdf)
- Related Josse-group work: for prediction, impute-then-regress works if the imputed value encodes missingness ("as conspicuous as possible"). — [arXiv 2104.03158](https://ar5iv.arxiv.org/html/2104.03158)
- A preliminary UCI-HAR study (GitHub repo, unreviewed) with synthetic noise, drift, spikes and missing samples found that preprocessing helps only where its assumption matches the corruption. A Kalman layer trained end to end improved all four corruptions. I could not open the repo (HTTP 404), so this comes from a search snippet only. — [kalman-har-robustness](https://github.com/masud1901/kalman-har-robustness)
- An older HAR study applied median filtering before LSTM classification against salt-and-pepper (impulse) noise. This is cited as prior work in a 2026 paper. — [PMC12845535](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12845535/)

### Inferences
- "Fit on training only, apply per row" maps directly onto this pipeline as **flag -> mask -> repair**:
  1. Per feature, store training quantiles, for example q0.001 and q0.999 or median ± k·MAD, after the existing scaling.
  2. Flag a cell if it lies outside the range. Also flag NaN or inf, and exact-constant runs if a stuck sensor shows up as identical values across a feature group.
  3. Set flagged cells to NaN. Impute them with a regressor fitted on training rows, such as IterativeImputer, KNNImputer, or per-feature ridge regression from its highly correlated features. Alternatively, pass the NaN to XGBoost, which handles it natively.
  4. This turns several unseen corruption types (spikes, saturation, stuck values, large offsets) into a single "missing" problem, which is the one family that the theory above and Q3/Q4 below cover well.
- UCI-HAR-style features are highly redundant: mean, median, energy, IQR, and the same statistics across tBody and fBody domains. Regression imputation from correlated features should therefore recover a lot. This has not been verified; measure it with per-feature R² of the training-only regressor inside CV.
- Medians, MADs and rank transforms help against heavy-tailed or impulsive values, but they cannot fix gain/offset drift of moderate size that stays within range. Per-row window standardization already removes some per-row gain and offset at the signal level. Whether a feature-level per-row scheme adds anything is an empirical question.
- PCA-reconstruction projection is a linear DAE. It is cheap (top-k components fitted on training data). A robust variant is iterative: project, replace cells with large residuals by their reconstruction, and repeat. I found no HAR-feature evidence for or against it.
- A plain clip (as now) caps magnitude but still keeps an implausible value at the boundary. Flag-and-impute removes the value instead. This is a design argument, not a measured result.

### Gaps
- No paper found that applies flag-outliers-then-impute to precomputed HAR features and tests on corruption families held out from design.
- No quantitative comparison found of median/MAD vs quantile vs tanh soft clipping for classifier robustness on tabular data.
- The kalman-har-robustness numbers could not be retrieved.

## Q2. Training-side defenses (diverse corruption augmentation, missingness augmentation, mixup, adversarial training, smoothing, held-out families)

### Takeaway
Masking or missingness augmentation during training has the strongest tabular evidence for unseen test-time missingness. MIRRAMS keeps AUC at 87.6% under 30% unseen missingness, while XGBoost trained without missing values falls to 75.3%. Corruption-mixture augmentation (AugMix) generalizes on ImageNet-C, but follow-up work shows the gain shrinks on corruptions that are perceptually dissimilar from those used in augmentation. Augmentation helps roughly in proportion to how similar it is to the test corruption, and no single method helps on all shifts.

### Cited Findings
- MIRRAMS applies random masking (r=0.2) during training plus a confidence-thresholded consistency loss between masked and unmasked predictions, on a SAINT-style transformer with learned per-feature "missing" embeddings. — [MIRRAMS, arXiv 2507.08280](https://arxiv.org/html/2507.08280)
- MIRRAMS results averaged over 10 UCI/Kaggle datasets: on fully observed data, MIRRAMS 91.88% AUC vs XGBoost 91.17%. When trained without missing values and tested at 15% and 30% missingness, XGBoost fell 91.17 -> 82.33 -> 75.33 while MIRRAMS fell 91.88 -> 89.26 -> 87.58. On adult at 30%, XGBoost went 92.79 -> 72.37 and MIRRAMS 92.19 -> 90.02. Ablations: removing either consistency term lowers average AUC to 90.81 or 91.35. The method is sensitive to r when r is too large. The XGBoost missing-value configuration is not stated. — [MIRRAMS](https://arxiv.org/html/2507.08280)
- Missingness-robustness numbers without augmentation: a small leakage-controlled audit (LR, RF, XGBoost) found mean balanced accuracy fell from 0.964 to 0.811 under 40% MCAR. It is preliminary. — [Zenodo 23579514](https://zenodo.org/records/23579514)
- AugMix trains on stochastic chains of augmentations, mixed together, with a Jensen-Shannon consistency loss. ImageNet-C corruptions are seen only at test time. It reduces perturbation instability from 57.2% to 37.4% on ImageNet. — [AugMix, arXiv 1912.02781](https://arxiv.org/pdf/1912.02781)
- Mintun et al. built ImageNet-C-bar, a set of corruptions perceptually dissimilar from ImageNet-C. Augmentations tuned for ImageNet-C show significantly degraded robustness there. They measure the distance between augmentation and corruption with a "Minimal Sample Distance", which correlates strongly with the robustness gained. AugMix and DeepAugment still improve over baseline on ImageNet-C-bar. — [arXiv 2102.11273](https://arxiv.org/abs/2102.11273); [search snippet summary](https://ar5iv.arxiv.org/html/2102.11273)
- Hendrycks et al. "Many Faces of Robustness": data augmentation and larger models help on real-world shifts, and some methods consistently help on texture and local-statistics shifts. However, "no evaluated method consistently improves robustness" across all shifts. — [arXiv 2006.16241](https://arxiv.org/abs/2006.16241)
- HAR: Centaur trains with a stochastic corruption process (noise, missing runs per channel and per sensor, combinations). MCSTN (arXiv 2605.00913) uses corruption modelling and consistency training across corrupted views on PAMAP2, Opportunity and WISDM. It argues that the goal is stable representations under different corruption levels rather than perfect reconstruction. — [Centaur](https://arxiv.org/html/2303.04636); [MCSTN](https://arxiv.org/html/2605.00913)
- pmc_har (under revision at Pervasive and Mobile Computing) argues that "sample-level random masking overestimates sensor-failure robustness". It uses failure simulators calibrated on real PAMAP2 and OPPORTUNITY NaN traces (burst, persistent device loss, gradual ramp, iid) and evaluates with LOSO. Defenses compared: modality dropout and failure-aware training. Numbers are in CSVs that were not shown on the README. — [pmc_har](https://github.com/KMDR82/pmc_har)
- HeteroWear keeps 73.8% of full-channel performance after removing 50% of channels at test time, against 64.1% when trained from scratch. — [arXiv 2611.19027](https://arxiv.org/html/2611.19027)
- Certified ℓ0 robustness for tabular data: randomized ablation keeps a random subset of features and sets the rest to a special value. Feature partition aggregation (FPA) trains submodels on disjoint feature sets and votes. Deterministic smoothing has been done for decision-stump ensembles (NeurIPS 2022). These certify against a bounded number of changed features, not against noise level. — [FPA, AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/30106/31952); [DRS stumps, arXiv 2205.13909](https://arxiv.org/pdf/2205.13909)

### Inferences
- For this pipeline, the highest-value training-side change is probably **feature-group dropout augmentation**: randomly mask whole groups (a sensor axis, a domain, or a statistic family) to NaN or the imputed value, at multiple rates, in training rows only. Pair it with whichever repair is used at test time, so train and test see the same "masked then repaired" distribution. This matches both MIRRAMS and pmc_har's call for structured rather than iid masks.
- AugMix-style mixtures at the feature level: compose 2–3 random primitive corruptions per augmented row (Gaussian or Laplace noise, sparse spikes, group dropout, small gain/offset, quantization) and mix them. The MSD result implies the gain will be biggest for test corruptions similar to the primitives. So the primitives should be broad, and the evaluation should be **leave-one-corruption-family-out**: augment with K-1 families, test on the held-out one. That is the protocol that measures generalization to unseen corruption rather than to the training set of corruptions.
- For an RBF-SVM, augmentation multiplies kernel cost (about O(n²) to O(n³) in rows). Augmenting 7k rows ×3 is likely fine, while ×10 may not be. XGBoost scales linearly.
- Randomized smoothing gives formal guarantees only for ℓ0-bounded or Gaussian-bounded perturbations. For unknown-type real corruption, its practical value is that of test-time augmentation (Q3).

### Gaps
- No tabular or HAR-feature paper found that runs a leave-one-corruption-family-out protocol. MSD-style evidence exists only for images.
- No found evidence on mixup or adversarial training for tabular robustness to natural corruptions specifically.

## Q3. Model-side defenses (random subspace / feature bagging, native missing handling, robust SVMs, noisy MLP, median voting, TTA)

### Takeaway
Two model-side mechanisms suit per-row robustness. The first is random-subspace ensembles that vote only with members whose features are intact (Learn++.MF). The second is XGBoost's learned default direction for NaN. Both depend on corrupted cells first being turned into "missing" (Q1). Test-time augmentation on tabular rows has weak and mixed evidence.

### Cited Findings
- Learn++.MF (Polikar et al., Pattern Recognition 2010) trains many classifiers on random feature subsets. Instances with missing features are classified by majority vote of only those classifiers whose training features do not include the missing ones. The paper studies the effect of subset size and ensemble size. — [Polikar et al. 2010](https://users.rowan.edu/~Polikar/RESEARCH/PUBLICATIONS/pr10.pdf)
- Random Subspace Sampling (Cao & Wu, JCST 2024) fills missing values in each subspace by sampling from the feature's histogram, then combines subspace models. — [JCST 2024](https://jcst.ict.ac.cn/fileup/1000-9000/PDF/JCST-2024-2-16-1611-472.pdf)
- XGBoost: missing values are supported by default. For tree boosters, "branch directions for missing values are learned during training". gblinear treats missing as 0, and the `missing` parameter defaults to NaN. — [XGBoost FAQ](https://xgboost.readthedocs.io/en/stable/faq.html)
- Caveat: when a model is trained with no missing values, the learned default directions carry little information. In MIRRAMS's setting (trained without missing values), XGBoost lost about 16 AUC points at 30% test missingness, though the exact XGBoost missing configuration was not reported. — [MIRRAMS](https://arxiv.org/html/2507.08280)
- Josse et al. recommend missing-incorporated-in-attribute for trees. — [arXiv 1902.06931](https://pdf.arxiv.org/pdf/1902.06931)
- TTA: image-domain TTA gives consistent gains but can flip many correct predictions to wrong ones (Shanmugam et al., ICCV 2021). A 2024 tabular test-time adaptation paper states that typical augmentation for TTA is "often ineffective" for tabular data. In a mixed image-tabular study, naive TTA did not improve performance. — [Shanmugam ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf); [arXiv 2412.10871](https://pdf.arxiv.org/pdf/2412.10871); [iStructTab arXiv 2608.04348](https://arxiv.org/pdf/2608.04348)
- A deep tabular feature-selection benchmark (NeurIPS 2023) found that MLPs degrade as noise features are added, while FT-Transformers stay comparatively robust. — [arXiv 2311.05877](https://arxiv.org/pdf/2311.05877)

### Inferences
- **Feature-group subspace ensemble (Learn++.MF-style):** partition the 360 features by sensor or domain group. Train SVM or XGBoost members on random subsets of groups. At test time, drop members that use any flagged group and vote with the rest. This works per row with no test-set pooling. It is directly robust to dropped or stuck feature groups. Cost: M members × the cost of training one member. SVMs on fewer features are cheaper per kernel evaluation.
- **XGBoost with NaN-on-flag** only becomes robust if NaNs were seen during training. Combine it with missingness augmentation (Q2) so the default directions are learned on representative masks.
- **Median, or trimmed mean of member probabilities,** limits the effect of a single member that the corruption pushes far off. It is cheap, but there is no specific evidence for it.
- **Low-amplitude TTA** (average over K copies with small noise or random group masks plus repair) is most defensible when the model was trained with the same perturbations, as in randomized smoothing. Without that, the literature suggests little or no gain.
- RBF-SVM is sensitive to features that move far from the training support, because large distances drive the kernel toward 0. The current clip limits this. Flag-and-impute or group-subspace members address it more directly.

### Gaps
- No found numbers for Learn++.MF-type ensembles on HAR feature data, or against corruption beyond missingness.
- No evidence found on "robust SVM" variants (e.g. ramp loss, total-support-vector) for test-time feature corruption specifically. Most robust-SVM work targets label or training noise.

## Q4. Per-row corruption / OOD detection and routing

### Takeaway
Per-row detectors (Mahalanobis distance on preprocessed features, isolation forest, reconstruction error from PCA or a DAE) are standard and cheap. They work per row, and they are fitted on training data only. Their value here is less as a reject option and more as a trigger: they localize which cells or groups are corrupted (via per-feature residuals), and the row can then be sent to the mask-and-repair path or to a subspace ensemble. I found no paper that evaluates detect-and-route for HAR features under unseen corruption.

### Cited Findings
- Mahalanobis distance in feature space is a cornerstone OOD detector (Lee et al. 2018). A 2025 analysis shows its performance depends strongly on feature geometry and normalization. — [Dissecting Mahalanobis, arXiv 2510.15202](https://arxiv.org/html/2510.15202v2)
- Isolation forest scores each sample by average path length across random trees, giving a per-sample anomaly score. Alibi Detect implements both isolation forest and Mahalanobis for tabular outlier detection. — [isotree vignette](https://stat.ethz.ch/CRAN/web/packages/isotree/vignettes/An_Introduction_to_Isolation_Forests.Rmd); [Alibi Detect overview](https://medium.com/fifty-five-data-science/on-detecting-outliers-with-alibi-detect-dc96e518908e)
- Tabular OOD detectors exist that compare against Softmax and Mahalanobis baselines (e.g. DNN-GDITD, RFOD). — [arXiv 2409.00980](https://arxiv.org/pdf/2409.00980); [RFOD arXiv 2510.08747](https://arxiv.org/html/2510.08747v1)
- Selective classification under missingness (abstaining when features are missing) is studied for LR, RF and XGBoost with leakage control. — [Zenodo 23579514](https://zenodo.org/records/23579514)

### Inferences
- A cell-level detector (per-feature z or quantile range, plus the residual against a training-fitted regression from correlated features) is more useful than a row-level OOD score, because it tells you *what* to repair. A row-level Mahalanobis or PCA residual can then decide between the clean path (when no cells are flagged and the row score is low) and the robust path. This keeps clean accuracy intact, which addresses TableShift's warning that robustness methods cost in-distribution accuracy.
- Detector thresholds must be set from training-fold quantiles only, never tuned on the stress-test corruptions, to avoid overfitting to the project's own stress suite.

### Gaps
- No found benchmark of detector-plus-router systems on sensor feature vectors under unseen corruption types.

## Q5. Which methods have evidence of generalizing to corruption types NOT seen in training?

### Takeaway
Evidence for transfer to unseen corruptions exists mainly for: (a) diverse augmentation mixtures with consistency losses (AugMix, ImageNet-C). This transfer is partial and decays with dissimilarity (ImageNet-C-bar). (b) Masking or consistency training for unseen missingness rates and patterns (MIRRAMS, tabular). (c) Clean-to-training-manifold reconstruction (Centaur: trained at one noise level, tested at others). Distribution-shift benchmarks (TableShift, Many Faces) show that no single method helps on all shifts, and that robustness methods tend to trade away in-distribution accuracy.

### Cited Findings
- AugMix: state-of-the-art ImageNet-C robustness with corruptions never seen in training. — [arXiv 1912.02781](https://arxiv.org/pdf/1912.02781)
- ImageNet-C-bar: significant degradation on dissimilar corruptions, and gain correlates with augmentation-corruption similarity (MSD). — [arXiv 2102.11273](https://arxiv.org/abs/2102.11273)
- Many Faces: no evaluated method consistently improves robustness across all shifts. — [arXiv 2006.16241](https://arxiv.org/abs/2006.16241)
- TableShift (NeurIPS 2023 D&B, 15 binary tabular tasks): in-distribution and OOD accuracy are linearly related, and domain-robustness methods can shrink the shift gap but at the cost of in-distribution accuracy. I could not verify the exact wording of any claim that "no method beats ERM". — [TableShift, arXiv 2312.07577](https://arxiv.org/abs/2312.07577)
- TabFSBench (feature shift, removed features with mean imputation) reports large gaps between models trained on complete data and tested on shifted feature sets, compared with retrained models. — [arXiv 2501.18935](https://arxiv.org/pdf/2501.18935)
- MIRRAMS generalizes from r=0.2 training masks to 15–30% unseen test missingness with small loss. — [arXiv 2507.08280](https://arxiv.org/html/2507.08280)
- Centaur DAE trained at sigma=0.1 and tested at higher sigma keeps a large margin over baselines. — [arXiv 2303.04636](https://arxiv.org/html/2303.04636)
- pmc_har: iid random masking overestimates robustness to real structured sensor failures. In other words, generalization from the iid masks used for evaluation to real failure patterns is not guaranteed. — [pmc_har](https://github.com/KMDR82/pmc_har)

### Inferences — ranked candidate list for this pipeline
Ranked by (expected robustness on unseen corruption) × (evidence) / (cost and leakage risk):

1. **Cell-level flag -> NaN -> training-fitted regression or iterative imputation using redundant features** (Q1). This converts spikes, saturation, stuck values and large offsets into missingness. Cost: low (a per-feature range table plus one IterativeImputer or ridge set fitted per fold). Evidence: imputation theory plus DAE-cleaning results. Plug-in point: after StandardScaler, replacing or before the clip.
2. **Structured missingness / feature-group dropout augmentation during training**, matched to the repair used at test time (Q2). Evidence: MIRRAMS, pmc_har, HeteroWear. Cost: 2–3× training rows, which matters for the SVM.
3. **Feature-group random-subspace ensemble with availability-aware voting** (Learn++.MF). Robust to whole-group failure, and naturally per row. Cost: M × member training.
4. **AugMix-style mixed feature-level corruption augmentation** (noise, Laplace, sparse spikes, gain/offset, quantization, group dropout), validated **leave-one-family-out** (Q2/Q5). Evidence: AugMix, with MSD as a caution.
5. **XGBoost native NaN routing**, valid only once trained with NaNs from #2 (Q3).
6. **PCA / linear-DAE projection or a small MLP DAE on the 360-d vector**, trained to map corrupted training rows back to clean ones (Q1). Evidence comes from raw-signal DAEs (Centaur). The risk is that it learns only the corruption families used to train it.
7. **Row-level detector (Mahalanobis, PCA residual) as a router** between the clean model and the robust path, to keep clean accuracy (Q4, TableShift trade-off).
8. **Median or trimmed aggregation of ensemble probabilities.** Cheap, with no specific evidence.
9. **Test-time augmentation / randomized smoothing at inference.** Only together with matching training noise. The tabular evidence is weak.
10. **Robust-loss SVM variants.** No evidence found for test-time feature corruption.

- Overfitting guard: choose thresholds, mask rates and primitives from training-fold statistics and literature defaults. Report results on at least one corruption family that was never used during design, such as quantization or per-feature gain drift, alongside the stress suite.

### Gaps
- No HAR-feature-vector benchmark with a held-out corruption family was found. Every rank above is an inference that needs validation within the project's own nested CV.
- No evidence found on quantization or per-feature gain/offset drift robustness for tabular classifiers specifically.
- Full TableShift method-vs-ERM tables, and the numbers for pmc_har and kalman-har-robustness, were not retrieved.
