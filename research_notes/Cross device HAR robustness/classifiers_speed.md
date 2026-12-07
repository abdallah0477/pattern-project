# Classifiers for 561-feature smartphone HAR: accuracy, per-sample latency, and fixes for confused classes

Scope note: published UCI-HAR results are used only as evidence about how model families compare. They are not results on our data (devices A/B, 3604/3605 rows). Our own baseline is StandardScaler + LogisticRegression: 93.6% within-device CV and about 94% cross-device after offset handling.

## Q1. Reported accuracies of model families on 561-feature HAR data. Which come out on top?

### Takeaway
On the 561 hand-crafted UCI-HAR features, linear models (logistic regression, linear SVM) and RBF SVM are consistently at or near the top, at about 95-96.5% on the standard subject-held-out test split. Gradient boosting (LightGBM/XGBoost) is usually 1-2 points lower or statistically tied. Random Forest is lower again, and KNN and decision trees are lowest. This feature set behaves differently from the generic tabular benchmarks, where trees win.

### Cited Findings
- Rabbi, Fuad and Awal (arXiv:2103.16490) used all 561 features, a 70/30 split, and 5-fold stratified CV for model selection. Test accuracies: SVM 96.33%, LR 96.01%, ANN 93.8%, RF 90.05%, DT 80.3%. Accuracy rose as they increased the number of features from 100 to 500 — [arXiv 2103.16490](https://ar5iv.arxiv.org/html/2103.16490)
- In that paper, upstairs was the hardest dynamic class (recall 0.89 for SVM, 0.86 for LR, against 0.97 for walking). Sitting/standing recall was about 0.98-1.00 for SVM. Decision trees were weakest on sitting (recall 0.88) — [arXiv 2103.16490](https://ar5iv.arxiv.org/html/2103.16490)
- A project write-up (not peer reviewed) on the standard split, with 9 of 30 subjects held out for test (7,352 train and 2,947 test windows): LR 95.52%, SVM (RBF, C=10) 95.49%, LightGBM 93.45%, XGBoost 93.42%, RF 92.57% — [rajneeshbabu.github.io HAR](https://rajneeshbabu.github.io/human-activity-recognition/)
- Under subject-grouped CV, a search-result summary of a group-aware comparative study reported UCI-HAR macro-F1 of LightGBM 0.929±0.021, LR 0.925±0.031 and SVM 0.922±0.027, which is within one standard deviation, so effectively tied. I could only confirm the abstract myself. It says deep models on raw signals scored "slightly higher" on UCI-HAR, LightGBM beat the best deep model on KU-HAR (0.857 vs 0.828), and random (non-grouped) splits inflate macro-F1 by 0.033 on UCI-HAR and 0.093 on KU-HAR — [Pebrianto, arXiv 2610.23941](https://arxiv.org/abs/2610.23941). The per-model numbers come from a search snippet, and I did not see the table myself.
- Other secondary sources report a top SVM accuracy of about 96.57% in a four-way ANN/kNN/RF/SVM comparison, with kNN (k=23) at 90.40% test accuracy. These came from a search-engine summary of an academia.edu paper that I did not open — [academia.edu comparative analysis](https://www.academia.edu/44458611/Comparative_Analysis_of_Different_Machine_Learning_Classifiers_on_Human_Activity_Recognition_Applications)
- The original dataset paper (Anguita et al., ESANN 2013) used a multiclass SVM. The commonly cited "96%" figure appears in secondary citations, and I did not verify it in the original text — [ESANN 2013 paper](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf); [UCI dataset 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- General tabular benchmark (Grinsztajn et al. 2022, 45 datasets of about 10K samples): tree-based models (XGBoost, RF) remain state of the art on medium-sized tabular data. The authors attribute this to NN weaknesses: sensitivity to uninformative features, rotation invariance (not preserving feature orientation), and difficulty learning irregular functions — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815)
- Shwartz-Ziv & Armon 2022: XGBoost outperformed the deep tabular models they tested, including on those models' own datasets, and needed much less tuning. An ensemble of deep models plus XGBoost beat XGBoost alone — [arXiv 2106.03253](https://arxiv.org/abs/2106.03253)

### Inferences
- HAR-561 seems to be an exception to "trees win on tabular data". The features are engineered, smooth and highly redundant (many are linear transforms of the same signals), and the class boundaries are close to linear in that space. That favours LR, linear SVM and RBF SVM, which matches our 93.6% LR baseline being competitive.
- Expected ranking for our data, as a hypothesis to test rather than a fact: RBF-SVM ≈ LR ≈ linear SVM ≥ LightGBM/XGBoost/CatBoost > MLP > RF ≈ Extra Trees > KNN > single tree. A soft-voting or stacking ensemble of LR, SVM and GBM is the most likely way to gain about 0.5-1 point, consistent with Shwartz-Ziv & Armon's finding that ensembles beat single models.
- Random splits inflate HAR scores (Pebrianto). Our cross-device evaluation (train A, test B and the reverse) is the honest analogue of subject-grouped CV and should drive model selection.

### Gaps
- I found no source with UCI-HAR-561 numbers for Extra Trees, CatBoost, TabNet, FT-Transformer, or a 1D-CNN applied to the 561-dim feature vector. HAR-Net (arXiv 1810.10929) fuses hand-crafted and deep features, but its PDF could not be parsed. Deep HAR papers mostly use raw 9-channel signals, not the 561 features.
- I did not open the full Pebrianto table, so I cannot confirm its per-model numbers or which models it included beyond LightGBM and CNNBiLSTMAttn.

## Q2. Which models degrade most under feature offset/scale shift across devices?

### Takeaway
Device heterogeneity is a documented, significant cause of HAR accuracy loss, and the size of the loss depends on the recognition technique (Stisen et al., SenSys 2015). I found no source that ranks model families on 561-feature robustness to a calibration offset. The reasoning below is therefore inference. Fixing the offset at the feature level before any model is the robust fix.

### Cited Findings
- Stisen et al. ("Smart Devices are Different", ACM SenSys 2015; 36 devices, 13 models, 4 manufacturers): on-device sensor and sensor-handling heterogeneities "impair HAR performances significantly", and the impairment "depends on the type of recognition technique used" — [DOI 10.1145/2809695.2809718](https://www.doi.org/10.1145/2809695.2809718); [SDU portal](https://portal.findresearcher.sdu.dk/da/publications/smart-devices-are-different-assessing-and-mitigating-mobile-sensi/)
- Accelerometers on different phones of the same model show perceptible differences that degrade recognition. Device-variability sources include sensor sensitivity, sampling rate, range and noise — summarised in search results citing [Bias Normalization for Sensors in Smart Devices (PMC12693860)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12693860/) (I read the snippet only, not the full text).
- scikit-learn: linear models predict via a dot product, so a constant offset δ on the input features shifts every logit by w·δ — [sklearn computational performance](https://scikit-learn.org/stable/computing/computational_performance.html) (the dot-product formulation is from this page; the shift algebra is mine).

### Inferences
- Trees and GBMs: these are invariant to monotonic transforms of a feature only when the same transform is applied at train and test time. An offset applied to one device only moves samples across fixed split thresholds, so it can flip many decisions abruptly. GBMs with many shallow splits on the 121 shifted features could degrade more sharply than LR, which degrades gradually (the logit shifts by w·δ). With a large δ, though, both fail.
- RBF SVM and KNN: distance-based, so an offset on 121 of 561 dimensions moves every test point away from all training points in Euclidean space. These are probably the most sensitive.
- In practice, neutralise the offset before the classifier, for example with per-device standardization of the 121 affected features, subtracting the estimated device mean, or dropping the affected block. Then the choice of model can be made on accuracy. Pick a model that stays good when trained on A and tested on B.

### Gaps
- No source found that directly compares LR vs SVM vs GBM vs RF under a controlled synthetic offset on HAR features. A quick experiment on our data (inject ±kσ offsets on the 121-feature block) would fill this gap.
- I did not read the mitigation method of Stisen et al. in full.

## Q3. Sitting vs standing (and walking vs upstairs/downstairs) confusion: causes and fixes

### Takeaway
Sitting vs standing is the hardest pair on smartphone HAR. Both are static, and a waist or pocket phone sees a similar gravity orientation. Walking vs upstairs is the hardest dynamic confusion. Documented fixes are a hierarchical static/dynamic split followed by specialised sub-classifiers, orientation/gravity-angle features, and sit-stand-specific features or context.

### Cited Findings
- On UCI-HAR, sitting vs standing is the hardest pair. For the best LR model, about 48 sitting windows were misclassified as standing, giving per-class accuracy of sitting 93% and standing 94%. Walking was 96%, upstairs 95% and downstairs 94% — [rajneeshbabu.github.io HAR](https://rajneeshbabu.github.io/human-activity-recognition/)
- Static vs dynamic activities are easy to separate, even with a single accelerometer feature (Rabbi et al., Fig. 2). Upstairs had the lowest dynamic recall (SVM 0.89, LR 0.86) — [arXiv 2103.16490](https://ar5iv.arxiv.org/html/2103.16490)
- Cause: sitting and standing can be misclassified because pelvis orientation can be similar. A clinical-trials smartphone HAR study attributes lower sit/stand accuracy to the similarity of the smartphone sensor signals — search snippets of [arXiv 2010.16052](https://arxiv.org/pdf/2010.16052v1) and [arXiv 2508.05175](https://arxiv.org/pdf/2508.05175) (I did not open the full texts).
- Hierarchical fixes found in the search results:
  - A hierarchical classifier that adds the sit-to-stand and stand-to-sit transition phases.
  - A tree-structured hierarchy with neural networks: stationary vs non-stationary first, then sitting/standing/lying.
  - Context-based ensembles with sit-stand-specific features, reported to raise sit-stand accuracy from 62% to 86%.

  Sources: [arXiv 2010.16052](https://arxiv.org/pdf/2010.16052v1); [EPFL 2-tier ISWC paper](https://infoscience.epfl.ch/record/175232/files/iswc_2tier.pdf?version=1); [CS230 report](https://cs230.stanford.edu/projects_spring_2021/reports/11.pdf). These are search snippets only, and I could not match each claim to its paper with certainty.
- Orientation-angle feature: a PMC paper uses the angle needed to rotate the upright direction onto the IMU's mean orientation. This separates standing from sedentary postures with a single, arbitrarily oriented IMU — [PMC6651658 / Sensors 19(13):2845](https://doi.org/10.3390/s19132845) (the snippet was read; the PMC page was CAPTCHA-blocked).
- UCI-HAR separates gravity from body acceleration with a Butterworth low-pass filter at 0.3 Hz. The gravity component therefore carries the posture/orientation information — [UCI dataset 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

### Inferences
- Concrete fixes to try on our data, cheapest first:
  1. **Two-stage hierarchy.** A static/dynamic gate (near-perfect) feeds two specialised models: a 3-class static model (sit/stand/lay) and a 3-class dynamic model (walk/up/down). Each can have its own features and hyperparameters, for example an RBF SVM or GBM on the static subset where boundaries may be non-linear. Laying is trivially separable by gravity orientation.
  2. **Binary sit-vs-stand specialist** trained only on sit+stand rows, applied when the main model's top-2 are {sit, stand}. Tune its decision threshold on cross-device validation, not on within-device validation.
  3. **Gravity-angle features.** The UCI-style 561-vector usually contains angle(X/Y/Z, gravityMean)-type features and tGravityAcc statistics (from my prior knowledge of features_info.txt; not verified this session). Check whether these sit inside the 121-feature offset block. If they do, device offset correction is critical precisely for sit/stand.
  4. **Class-specific thresholds or bias offsets on logits** for the sit/stand pair, tuned by CV, to trade sitting vs standing errors.
  5. For walk vs upstairs/downstairs: frequency-domain and vertical (gravity-aligned) acceleration features matter most. A dedicated dynamic sub-model is the analogous fix.
- Class weighting is unlikely to help much because our classes are balanced. Threshold or bias tuning on the confused pair is the more relevant lever.

### Gaps
- No quantified before/after numbers for a hierarchical classifier on UCI-HAR-561 specifically.
- I did not verify the exact list of angle() features in the 561 set (the UCI landing page does not list them; see features_info.txt in the zip).

## Q4. Per-sample single-row inference latency in Python

### Takeaway
Single-row prediction in scikit-learn is dominated by Python and validation overhead, not arithmetic. Published single-row numbers range from tens of µs (an ONNX/compiled tree model) to milliseconds (an sklearn ensemble). For LR or a linear SVM on 561 features, the math is one 561×6 dot product, so latency is overhead-bound. Converting to ONNX Runtime, or computing the dot product directly in numpy, removes most of it.

### Cited Findings
- scikit-learn docs:
  - Bulk prediction is always faster, "for some [estimators] by 1 to 2 orders of magnitude".
  - Validation adds per-call overhead. The finiteness check is a full pass over the data and can be disabled with `SKLEARN_ASSUME_FINITE`, `sklearn.set_config(assume_finite=True)`, or `config_context(assume_finite=True)`.
  - Latency grows at least linearly with the number of features.
  - Linear models all share the same dot-product predict cost.
  - Kernel SVM latency scales linearly with the number of support vectors.
  - Tree ensembles scale linearly with the number of trees and with depth.
  - Feature extraction often dominates; in the Reuters example it was 100-500x the prediction time.

  Source: [sklearn Computational Performance](https://scikit-learn.org/stable/computing/computational_performance.html). The page gives no absolute µs numbers; it points to the Prediction Latency example.
- sklearn-onnx official benchmark (VotingRegressor = GBR + RF + LinearRegression, 10 features), average time per observation:

  | Batch size | scikit-learn | ONNX Runtime |
  |---|---|---|
  | 1 | 7.5 ms | 41 µs |
  | 10 | 0.77 ms | 7 µs |
  | 100 | 86 µs | 3 µs |

  "ONNX runtimes are much faster than scikit-learn to predict one observation" — [sklearn-onnx benchmark](https://onnx.ai/sklearn-onnx/auto_tutorial/plot_bbegin_measure_time.html)
- ONNX Runtime docs example (RF on Iris, one-at-a-time): about 6.9 ms in sklearn vs about 0.24 ms in ORT. This comes from a search snippet whose column labels were unclear — [onnxruntime train-convert-predict](https://onnxruntime.ai/docs/api/python/auto_examples/plot_train_convert_predict.html)
- A peer-reviewed study (one-class models, desktop and Raspberry Pi 4) found ORT at least about 14x faster than sklearn per sample for most models on desktop — [annals-csis.org 3594](https://annals-csis.org/Volume_35/drp/pdf/3594.pdf) (snippet only)
- lleaves README (LightGBM model, NYC-taxi, i7-4770, minimum of 20,000 runs), single-row (batch 1): LightGBM 52.3 µs, ONNX Runtime 11.0 µs, Treelite 28.0 µs, lleaves 9.6 µs. lleaves compiles a LightGBM model.txt via LLVM, runs on Linux/macOS only, and its API is a subset of Booster — [lleaves GitHub](https://github.com/siboehm/lleaves)
- sklearn-onnx converts to float32 by default, which can change outputs slightly — Microsoft blog via search snippet [opensource.microsoft.com](https://opensource.microsoft.com/blog/?p=84128)

### Inferences
- For our timing setup (one CSV per sample, timer around preprocessing + prediction):
  - Read the CSV outside the timer if the rules allow. Inside the timer, use a numpy array of shape (1, 561), not a pandas DataFrame. pandas input triggers feature-name checks and conversion.
  - Precompute the scaler and LR into a single affine map: z = x·W' + b', with W' = W/σ and b' = b − (μ/σ)·W. Prediction is then one `argmax(x @ W' + b')` in numpy, a few µs for 561×6. The offset correction for the 121 features can be folded into b' as well.
  - Warm up once before timing, so the first call's imports, allocation and BLAS initialisation are excluded.
  - Call `sklearn.set_config(assume_finite=True)` if staying in sklearn.
  - Set single-threaded BLAS (e.g. `OMP_NUM_THREADS=1`) to avoid thread-spawn overhead on tiny inputs. This is a commonly reported effect that I did not verify with a source this session.
- Expected ordering of per-sample latency (inference): numpy LR/linear SVM (µs) < ONNX/lleaves GBM (~10-50 µs) < sklearn LR pipeline (~0.1 ms order) < RBF SVM (scales with the number of support vectors; thousands of SVs × 561 dims is 10^6 flops, likely sub-ms to ms) < sklearn RF/ensembles (ms). Exact numbers must be measured on our machine.
- Because accuracy dominates the ranking, a slightly slower but more accurate ensemble is acceptable. Still, export it (ONNX, or lleaves for LightGBM) to keep runtime in the tens of µs.

### Gaps
- No source gives a measured single-row latency for sklearn LogisticRegression or SVC on exactly 561 features. I did not run a benchmark; this is a quick local measurement to do.
- No direct numbers found for treelite vs lleaves on XGBoost/CatBoost models (CatBoost has its own fast applier; not researched).

## Q5. Hyperparameter tuning and calibration

### Takeaway
Use nested or grouped CV (here, cross-device: train on A, validate on B and the reverse) to select hyperparameters without optimistic bias. LR is usually well calibrated already. RF and SVMs are not, so calibrate them (sigmoid, isotonic, or temperature) before soft-voting or stacking.

### Cited Findings
- Selecting parameters on the same CV used for evaluation gives an overly optimistic score. In sklearn's iris SVC example the average gap was about 0.0076 (std 0.0078). The size of the effect depends on dataset size and model stability. Reference: Cawley & Talbot 2010, JMLR — [sklearn nested vs non-nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html); [Inria sklearn MOOC](https://inria.github.io/scikit-learn-mooc/python_scripts/cross_validation_nested.html)
- Calibration (sklearn docs):
  - LogisticRegression is more likely to be well calibrated on its own, given a well-specified model and a tuned C.
  - RandomForest probabilities avoid 0 and 1, giving a sigmoid-shaped calibration curve. LinearSVC is even more sigmoid, as is typical of max-margin methods. GaussianNB pushes probabilities toward 0 and 1.
  - `CalibratedClassifierCV` methods:
    - "sigmoid" (Platt) is best for small samples.
    - "isotonic" performs as well or better with more than about 1000 samples, but can overfit.
    - "temperature" (multiclass only) learns a single T and does not change accuracy.
  - `ensemble=True` averages k calibrated fold models and is usually slightly more accurate. `ensemble=False` gives a smaller, faster model.
  - Multiclass calibration is applied one-vs-rest and then renormalised.
  - Fit calibrators on data disjoint from the training data, or use `FrozenEstimator` with a held-out calibration set.

  Source: [sklearn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
- XGBoost needs far less tuning than deep tabular models — [arXiv 2106.03253](https://arxiv.org/abs/2106.03253)

### Inferences
- With about 3.6k rows per device, isotonic calibration per device is feasible (>1000 samples), but temperature scaling is safer for multiclass and keeps accuracy unchanged.
- For a soft-voting or stacking ensemble, use calibrated members. With `ensemble=False`, inference cost stays close to a single model, which matters for the latency ranking.
- Optuna (TPE) over C for LR/SVM, gamma for RBF, and num_leaves/learning_rate/n_estimators/min_child_samples/feature_fraction for LightGBM is standard. The objective should be cross-device accuracy (A→B and B→A averaged), not within-device CV, to avoid choosing hyperparameters that exploit device-specific offsets.

### Gaps
- No Optuna-specific documentation was fetched this session. Optuna recommendations are from general practice, not cited.
- No HAR-specific evidence found on whether calibration improves ensemble accuracy (as opposed to probability quality).
