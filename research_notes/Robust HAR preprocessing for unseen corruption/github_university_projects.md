# GitHub, Kaggle and university projects on UCI-HAR (561 features): robustness, cross-subject/cross-device generalization, preprocessing

Scope note: about 22 tool calls. Several primary PDFs (the CS229 Canova & Shemaj 2016 report, the arXiv 2610.23941 PDF) could not be text-extracted locally because no PDF tools were installed, so for those I used the arXiv HTML version or search snippets only. No Kaggle notebook surfaced in search with verifiable content (Kaggle pages are JS-rendered), so Kaggle-specific claims are thin. Treat this as a partial catalogue.

## Ranked catalogue (summary of ideas applicable to single-row 561/360-dim feature vectors)

Ranked by (expected robustness value for unseen device/corruption) x (applicability to precomputed per-row features, no pooled test stats) x (strength of evidence):

1. **Subject/group-aware CV with all preprocessing (scaler, imputer, PCA, feature selection) fit inside the training fold.** This is a protocol fix, not a feature trick, but it is the main lever for honest robustness estimates. Evidence: group-split vs random-split macro-F1 0.935 vs 0.967 on UCI-HAR ([arXiv 2610.23941](https://arxiv.org/html/2610.23941)). Applies directly.
2. **Training-time corruption (Gaussian noise + random masking) plus imputation (KNN better than mean/median) for missing-sensor robustness.** Evidence: on UCI-HAR, KNN imputation recovered activity accuracy from about 77-80% (missing data) to 88.6-93.6% vs a 93.89% clean baseline ([arXiv 2505.06730](https://arxiv.org/html/2505.06730v1)); Centaur trained with noise + masking for robust fusion ([arXiv 2303.04636](https://arxiv.org/pdf/2303.04636)) but on raw-signal datasets, not UCI-HAR. For 561-feature rows: KNN imputation of a corrupted row against a *training* reference bank is per-row and legal; masking accelerometer-block vs gyroscope-block features at train time is a direct analogue.
3. **Hierarchical static/dynamic split (two-stage or expert models) to attack Sitting vs Standing.** Evidence: FusionActNet pretrains separate static and dynamic residual experts, then fuses with a guidance module, 97.35% on UCI HAR ([arXiv 2310.02011](https://arxiv.org/html/2310.02011v2)). Works on raw signals in the paper; the idea (a dedicated static-posture classifier fed by gravity/angle features) transfers to feature rows.
4. **Gravity-direction / angle features for posture separation.** The 561 set already contains `angle(...)` features and tGravityAcc features derived from a 0.3 Hz Butterworth low-pass split ([UCI dataset page](https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones)). A 2019 paper uses the angle between the upright direction and mean IMU orientation to separate standing from sedentary postures, robust to arbitrary or changed device orientation ([PMC6651658](https://pmc.ncbi.nlm.nih.gov/articles/PMC6651658)). Applicable per row, but device-orientation-sensitive (see Inferences).
5. **Linear projection / reduction (LDA, PCA+LDA, LDA as classifier).** LDA as the classifier reached 96.43% on UCI-HAR ([arXiv 2307.15905](https://arxiv.org/pdf/2307.15905)); PCA+LDA to 5 dims + KNN about 0.953 ([nicofretti/HAR](https://github.com/nicofretti/HAR)); PCA+LDA beat LDA alone by 2.5 points and PCA alone by 3.3 points with C4.5 ([student paper](https://mattcann1.github.io/mattcann1/Feature%20Reduction%20using%20PCA,%20LDA,%20AND%20PCA+LDA%20to%20Improve%20Decision%20Tree%20C4.5%20Classification%20of%20Human.pdf)). All on the standard split, with no robustness testing reported.
6. **Learned rotation of IMU axes (rTsfNet multi-head 3D rotation) for orientation invariance.** 97.76% with rotation vs 96.71% without on the standard UCI-HAR split ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)). Needs raw signals, so it does **not** apply to precomputed rows. It is still a signal that axis-orientation variation matters.
7. **Compact feature subsets.** 561 reduced to 66 features at 98.72% with random forest ([PMC7218853 / related](https://pmc.ncbi.nlm.nih.gov/articles/PMC7218853)). Search-snippet only; split unverified. Fewer features means a smaller corruption surface, but there is no robustness evidence.
8. **Domain-generalization objectives (IRM/CORAL-style etc.).** Large studies find DG algorithms only marginally beat ERM ([Domain Generalization for Smartphone HAR, arXiv 2609.14863](https://arxiv.org/abs/2609.14863); [HAROOD, arXiv 2512.10807](https://arxiv.org/abs/2512.10807)). The evidence puts these low on the list.

## What do top UCI-HAR projects do beyond plain SVM/LR?

### Takeaway
Strong projects on the 561 features mostly get about 95-97% on the standard subject-disjoint split from linear models (SVM/LDA/LR) and simple reductions (PCA/LDA). The highest published numbers (about 97.3-97.8%) come from raw-signal deep models with orientation or hierarchy tricks that do not transfer directly to precomputed rows. On the fixed split, feature engineering beyond the 561 set buys about 1 point.

### Cited Findings
- The original benchmark is an SVM on the 561 handcrafted features at 96.37% on the standard split (Anguita et al. 2013, as cited in [rTsfNet arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).
- rTsfNet (multi-head 3D rotation + handcrafted time-series features + MLP, no CNN) gets 97.76% accuracy / macro-F1 0.9779. Without rotation it drops to 96.71% ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).
- The same paper notes Ignatov (2018) reported 97.63% but used data centering that included test-set information. Without it, that result drops to seventh place in its table ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)). Ignatov's method combined a CNN with basic statistical features of the global time-series shape, in a user-independent setting ([Zenodo record](https://zenodo.org/record/8286104), authorship unverified from the snippet).
- The 561 features are built from time and frequency domain variables. Body/gravity acceleration is separated by a Butterworth low-pass filter with a 0.3 Hz corner ([UCI](https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones); [ESANN 2013](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)).
- LDA as classifier: 96.43% on UCI-HAR, the best of the classifiers compared, with SVM and boosting close ([arXiv 2307.15905](https://arxiv.org/pdf/2307.15905)).
- PCA then LDA down to 5 dims + KNN gives about 0.953 accuracy ([github nicofretti/HAR](https://github.com/nicofretti/HAR)).
- In a group-aware study (17 recomputed features per channel, not the 561), grouped-CV macro-F1 on UCI-HAR was LR 0.925, RF 0.910, SVM 0.922, LightGBM 0.929, CNN1D 0.934, CNNLSTM 0.936. Classical and deep models end up within about 1 point ([arXiv 2610.23941](https://arxiv.org/html/2610.23941)).
- Stanford CS229 2016 (Canova & Shemaj) used the same Galaxy S2 six-class data and emphasized generalizing to people not in training ([CS229 report](https://cs229.stanford.edu/proj2016/report/CanovaShemaj-HumanActivityRecognitionUsingSmartphoneData-report.pdf)). Methods and numbers could not be extracted (PDF not parseable here).
- CS229 2013 (Pratkanis & Kuspa) argued that earlier schemes are sensitive to how the phone is attached to the user and used GDA ([CS229 2013](https://cs229.stanford.edu/proj2013/PratkanisKuspa-ClassificationOfMobileDeviceAccelerometerDataforUniqueActivityIdentification.pdf)). This is a different dataset.

### Inferences
- Under subject-grouped CV, model families converge within about 1 point (0.91-0.94 macro-F1). Model choice is therefore a weak lever. Preprocessing for shift (corruption augmentation, group handling) is likely the larger one for unseen-device robustness.
- Since LDA and linear SVMs are already at the top, ensembles mainly add variance reduction. Robustness gains need to come from training-distribution design.

### Gaps
- I found no public project that evaluates time-domain-only vs frequency-domain-only subsets of the 561 features with robustness metrics.
- I found no verifiable MLP/1D-CNN-on-561-features project with grouped-CV numbers.

## Which projects explicitly address Sitting vs Standing confusion, and how?

### Takeaway
Sitting/Standing is the dominant error in every confusion matrix found (about 79% of errors in rTsfNet). The explicit remedies are (a) hierarchical static-vs-dynamic experts and (b) orientation/gravity-angle features. Neither is validated under device shift on the 561 features.

### Cited Findings
- rTsfNet confusion matrix on the UCI-HAR test split: Sitting 462 correct, 29 predicted as Standing; Standing 509 correct, 23 predicted as Sitting. That is 52 of 66 total errors ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).
- Group-aware CNNLSTM on UCI-HAR: STANDING recall about 0.822 and SITTING about 0.881, the lowest classes and frequently confused with each other ([arXiv 2610.23941](https://arxiv.org/html/2610.23941)).
- FusionActNet splits activities into Static and Dynamic superclasses, pretrains separate residual networks on each, then combines them with a guidance module. It reports 97.35% on UCI HAR ([arXiv 2310.02011](https://arxiv.org/html/2310.02011v2)).
- The angle of rotation between the upright direction and the recent-window average IMU orientation separates standing from sedentary (sitting/lying) using one IMU. This holds even when the IMU is arbitrarily oriented or re-oriented relative to the body ([PMC6651658](https://pmc.ncbi.nlm.nih.gov/articles/PMC6651658)).
- In UCI-HAR, the phone was fixed on the left side of the waist for the first trial and placed freely on the waist for the second ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)). Device orientation therefore already varies within the dataset.

### Inferences
- On 561-feature rows, the posture signal lives mostly in tGravityAcc-* and angle(X/Y/Z, gravityMean) features. These depend on how the phone is mounted, so an unseen device or mounting can rotate the gravity vector and move rows across the sit/stand boundary. Rotation-invariant summaries computable per row (for example the norm of gravityMean, or angles relative to the dominant gravity axis) are candidate additions, but I found no project that validated this on the 561 set.
- A dedicated static-posture sub-classifier (gated by a robust static/dynamic detector) limits where sit/stand errors can occur. Static vs dynamic separation is near-perfect in all confusion matrices found.

### Gaps
- No project found that reports sit/stand accuracy under device or orientation shift for 561-feature models.

## Which projects test robustness to noise, missing features or sensor failure on the 561-feature set?

### Takeaway
Very few. The only UCI-HAR-specific missing-sensor study found (arXiv 2505.06730) shows KNN imputation recovers most of the lost accuracy, but its protocol is underspecified. Other robustness work (noise + masking augmentation) is on raw-signal datasets.

### Cited Findings
- arXiv 2505.06730 (LSTM, UCI-HAR) simulated accelerometer and/or gyroscope failures in 1-10 s intervals across six scenarios. Activity accuracy fell from 93.89% to about 77-80%. After imputation it was 86.3-93.1% with SimpleImputer (mean/median) and 88.6-93.6% with KNNImputer, and KNN without PCA was best ([arXiv 2505.06730](https://arxiv.org/html/2505.06730v1)).
  - Leakage risk: the paper does not say whether the imputers/PCA/scalers were fit on training only, nor whether the test set masking matched the training masking. Its subject-recognition task used a random split ([arXiv 2505.06730](https://arxiv.org/html/2505.06730v1)).
  - The paper reports 345 accelerometer and 213 gyroscope features ([arXiv 2505.06730](https://arxiv.org/html/2505.06730v1)), so per-sensor feature blocks of the 561 vector can be masked as a unit.
- Centaur (Xaviar et al.) was trained with added Gaussian noise and random masking of readings. It reports 11.59-17.52% higher accuracy than two related robust-fusion baselines under consecutive missing data across channels, on PAMAP2/OPPORTUNITY/HHAR, not UCI-HAR ([arXiv 2303.04636](https://arxiv.org/pdf/2303.04636)).
- A wavelet multilevel network claims robustness to noise and missing values across seven datasets and argues imputation itself can add noise ([arXiv 2402.09434](https://arxiv.org/html/2402.09434v1)).
- A 2025/26 PMC paper notes that prior HAR studies generally did not explicitly evaluate robustness under synthetic noise injection ([PMC12845535](https://pmc.ncbi.nlm.nih.gov/articles/PMC12845535)). That supports the view that this is an under-studied area.
- Feature-level Gaussian noise at 5/10/20/30% was used to test Wave-loss SVMs on UCI/KEEL datasets other than HAR ([arXiv 2404.18101](https://arxiv.org/pdf/2404.18101)). This gives a protocol template.

### Inferences
- For the target model: (1) at train time, randomly zero, mean-fill or noise whole feature groups (acc block, gyro block, time vs freq, a given sensor axis). (2) At test time, apply per-row imputation using a reference bank or per-feature training statistics only. Both respect the no-pooled-test-statistics constraint.
- KNN imputation against the training bank outperformed mean imputation in the one UCI-HAR study. It is per-row and leakage-safe if the bank is training-only.

### Gaps
- No found project tests additive Gaussian noise, scale/gain shift, or feature dropout directly on the 561 features with an SVM/LR/MLP and reports degradation curves.

## Which projects do cross-subject or cross-device evaluation, and what preprocessing helped?

### Takeaway
UCI-HAR's official split is already subject-disjoint (21 train / 9 test subjects), and grouped CV costs about 3 points of macro-F1 vs random split. Cross-dataset/device transfer causes large drops. Benchmarks find DG algorithms barely beat ERM, and per-dataset normalization is the common preprocessing.

### Cited Findings
- Subject-grouped (StratifiedGroupKFold) vs random split on UCI-HAR: macro-F1 0.935 vs 0.967 (+0.033). On KU-HAR the gap is 0.801 vs 0.894. Scalers were fit on the inner training data only ([arXiv 2610.23941](https://arxiv.org/html/2610.23941)).
- Hinkle et al. 2021 reported that LOSO on UCI-HAR yields lower accuracies than the standard split/CV, for example 73.17% for one classifier ([Hinkle 2021 via search snippet](https://userweb.cs.txstate.edu/~v_m137/assets/pdf/Hinkle2021-Model_Evaluation.pdf)). The fetch timed out, so the classifier and features are unverified.
- Subject 14 in UCI-HAR is an outlier, and accuracy changes depending on whether it is in the test set ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)). The IMU-based HAR benchmark uses validation subjects 7 and 22 and test subjects 2, 4, 9, 10, 12, 13, 18, 20, 24 ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).
- Cross-dataset: models trained on one dataset and tested on another drastically deteriorate. The causes are unit, sampling-rate and label-encoding differences, and UCI-HAR has low device variability ([search summary of arXiv 2306.13735 / DAGHAR, PMC11531562](https://pmc.ncbi.nlm.nih.gov/articles/PMC11531562); [arXiv 2512.17983](https://arxiv.org/pdf/2512.17983)). A LoRA HAR paper z-normalized each dataset separately before training ([arXiv 2512.17983](https://arxiv.org/pdf/2512.17983)).
- A Cambridge paper proposes leave-datasets-out as the dataset-level analogue of LOSO ([Cambridge HASCA'22](https://mobile-systems.cl.cam.ac.uk/papers/hasca22.pdf)).
- HAROOD (KDD 2026) benchmarks 16 methods over cross-person, cross-position, cross-dataset and cross-time settings and finds no single method consistently outperforms the others. Code: [github.com/AIFrontierLab/HAROOD](https://github.com/AIFrontierLab/HAROOD) ([arXiv 2512.10807](https://arxiv.org/abs/2512.10807)).
- A domain-generalization study with more than 410,000 runs on smartphone HAR (cross-dataset, cross-position) found alternatives rarely beat ERM consistently. Source-validation model selection recovered only 53% (cross-dataset) and 26% (cross-position) of the oracle gain ([arXiv 2609.14863](https://arxiv.org/abs/2609.14863)).

### Inferences
- Per-dataset z-normalization is a pooled-statistics method. For the target (single-row test, unseen device), it is not allowed at test time unless reframed as a per-row operation (for example normalizing a row by its own block norms).
- The weak model-selection recovery from source validation (26-53%) supports choosing robustness settings by leave-one-group-out on training subjects/devices plus synthetic corruption, not by in-distribution validation alone.

### Gaps
- No found project trains on UCI-HAR 561 features and evaluates on a different phone's 561-feature vectors (the original feature pipeline is MATLAB and rarely recomputed for other devices).
- Exact HAROOD/BenchHAR per-dataset numbers for UCI-HAR were not retrieved.

## Common leakage mistakes in public UCI-HAR projects

### Takeaway
The documented ones are: random splits or k-fold that mix subjects (+3 points on UCI-HAR, up to about 10-16% elsewhere), using test-set statistics for centering/normalization (Ignatov 2018), preprocessing (imputer/PCA/scaler) fit before splitting, and checkpoint selection on the test set.

### Cited Findings
- Random vs grouped split on UCI-HAR inflates macro-F1 by 0.033 ([arXiv 2610.23941](https://arxiv.org/html/2610.23941)).
- k-fold CV inflated HAR performance by about 10%, and about 16% with overlapping windows ([Dehghani et al., arXiv 1904.02666](https://pdf.arxiv.org/pdf/1904.02666)). Another study reports about 13% overestimation across three datasets including UCI-HAR ([PMC8954513](https://pmc.ncbi.nlm.nih.gov/articles/PMC8954513)).
- "Too Good To Be True" reviews many HAR studies that use sliding windows + random k-fold and calls the results biased ([arXiv 2310.11950](https://ar5iv.labs.arxiv.org/html/2310.11950)). The UVA paper on accuracy overestimation makes the same point ([UvA](https://pure.uva.nl/ws/files/154662777/AccOverestimation_PerFail.pdf)).
- UCI-HAR windows overlap by 50% (128 samples) ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)). Adjacent rows are therefore near-duplicates, which is why random row splits leak.
- Test-set information was used in data centering (Ignatov 2018) ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).
- arXiv 2505.06730 does not state where its imputer/PCA were fit and used a random split for its subject task ([arXiv 2505.06730](https://arxiv.org/html/2505.06730v1)).
- rTsfNet warns that unclear splits can overfit when the anomalous subject 14 lands in training ([arXiv 2310.19283](https://arxiv.org/html/2310.19283v3)).

### Inferences
- Checklist for the target: GroupKFold by subject (and by device if available). Put the scaler, imputer, feature selection, PCA/LDA and calibration inside each fold. No test-time batch stats. Report with and without subject 14. Never tune on the official test subjects.

### Gaps
- I could not verify specific Kaggle notebooks committing these errors (Kaggle content not retrievable). The general pattern is documented in the review papers above.

## Course competitions with a corrupted/shifted hidden test set

### Takeaway
I found no public record of a university course competition on UCI-HAR with a deliberately corrupted or noisy hidden test set, or of winning-team write-ups.

### Cited Findings
- Searches over CS229 archives found HAR projects (2013, 2016) focused on generalizing to new users and phone attachment sensitivity, but not corrupted test sets ([CS229 2016](https://cs229.stanford.edu/proj2016/report/CanovaShemaj-HumanActivityRecognitionUsingSmartphoneData-report.pdf); [CS229 2013](https://cs229.stanford.edu/proj2013/PratkanisKuspa-ClassificationOfMobileDeviceAccelerometerDataforUniqueActivityIdentification.pdf)).
- The closest analogues are OOD benchmarks (HAROOD cross-position/cross-dataset; [arXiv 2512.10807](https://arxiv.org/abs/2512.10807)) and robustness papers that inject noise/masking ([arXiv 2303.04636](https://arxiv.org/pdf/2303.04636)).

### Inferences
- Lacking competition precedent, the most defensible approach is the one robustness papers use: simulate the expected corruptions (feature-block dropout, additive noise, gain/offset shift, axis rotation effects on gravity features) at train time, and validate on held-out subjects with those corruptions applied.

### Gaps
- No Kaggle InClass or university "robust HAR" competition found. This may exist on Kaggle InClass but was not indexed by search.
