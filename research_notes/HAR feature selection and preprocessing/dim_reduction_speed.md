# Dimensionality Reduction for Robust Cross-Device HAR and Its Effect on Per-Sample Inference Speed

Project context (verified by the project, not by these sources): 360 kept precomputed features, 6 classes, 2 training devices. Per-row median/std standardization inside 20-column windows, then StandardScaler, clip at ±10, and gain/offset augmentation. LODO accuracy: HGB 97.84/98.09 (~7 ms/sample), LogReg 97.25/96.84 (~0.4 ms/sample). Synthetic stress test: mean 97.2, worst seed 68.7. Each test row is predicted alone, so any projection must be fitted on training data only.

Budget note: about 17 search/fetch calls were used. Several primary PDFs could not be opened: the Grinsztajn PDF was too large (the ar5iv HTML version was used instead), and the Springer chapter was behind a login. Those gaps are flagged below.

## Q1. PCA / LDA / kernel PCA / random projections / ICA / PLS / autoencoders: effects on HAR accuracy and robustness to shift

### Takeaway
On UCI-HAR-style 561-feature sets, published PCA and LDA results reach roughly 95-98% accuracy after reduction, but none shows a gain over a strong classifier on all features. The evidence is mostly weak (student projects, small venues), and I found no study measuring robustness to device shift after reduction. With already-high accuracy (~97-98%), expect reduction to keep accuracy roughly level or lower it slightly; any claim that it helps must come from our own LODO and stress-test runs.

### Cited Findings
- A PCA then LDA pipeline (561 features down to 5 LDA dimensions, the C-1 limit for 6 classes) with kNN reports about 0.95 accuracy on UCI-HAR. Errors concentrate on sitting vs standing. This is a personal GitHub project, not peer-reviewed. — [nicofretti/HAR](https://github.com/nicofretti/HAR)
- A University of Waterloo student report compares PCA, LDA and PCA+LDA as preprocessing for a C4.5 tree on UCI-HAR, motivated by the 561 features. I could not get its HAR accuracy figures from the search snippet. — [Cann, Feature Reduction using PCA, LDA, and PCA+LDA (PDF)](https://mattcann1.github.io/mattcann1/Feature%20Reduction%20using%20PCA,%20LDA,%20AND%20PCA+LDA%20to%20Improve%20Decision%20Tree%20C4.5%20Classification%20of%20Human.pdf)
- PCA with a CNN on UCI smartphone HAR reports 96.36% accuracy using the "top 92 features". — [MDPI Information 12(1):6](https://www.mdpi.com/2078-2489/12/1/6/htm)
- A non-PCA fast feature-reduction method went from 561 to 66 features and reports ~98.72% accuracy with a random forest (from an Academia.edu abstract, so low confidence). — [Academia.edu](https://www.academia.edu/100870730/Human_Activity_Recognition_Based_on_Smart_Phone_s_3_Axis_Acceleration_Sensor)
- An FPGA dimensionality-reduction paper finds that reduction methods behave differently across HAR datasets, and one method ("bilinear transform") drops accuracy below 60% on a HAR dataset. Reduction can clearly hurt. — [arXiv:1801.04014](https://arxiv.org/pdf/1801.04014)
- Autoencoders for HAR:
  - AERed (IEEE Sensors Journal 2023) proposes a symmetric autoencoder-decoder to reduce features in wearable HAR, aimed mainly at lower computational cost. — [AERed, HKBU scholars](https://scholars.hkbu.edu.hk/en/publications/aered-an-autoencoder-decoder-dimensionality-reduction-method-for-/)
  - ConvAE-LSTM (IEEE Access 2022) uses convolutional autoencoders on raw smartphone signals. — [Northumbria](https://researchportal.northumbria.ac.uk/en/publications/convae-lstm-convolutional-autoencoder-long-short-term-memory-netw/)
  - A Springer chapter compares sparse autoencoders, denoising autoencoders and PCA for smartphone HAR. Its results were behind a paywall and not verified. — [Springer 10.1007/978-3-319-13817-6_11](https://link.springer.com/doi/10.1007/978-3-319-13817-6_11)

### Inferences
- **LDA (≤5 dims):**
  - LDA is fitted on the pooled within-class covariance of 2 devices. Under device shift, the class means and covariances in the new device move, and a 5-dim projection has no redundancy to absorb that. I would expect it to be fragile in the synthetic stress test (where our worst seed is already 68.7).
  - LDA *as extra features* (5 columns appended for a tree or LogReg) is lower risk than LDA *as a replacement*.
- **PCA:**
  - PCA is unsupervised and keeps high-variance directions. After augmentation, part of that variance is the injected gain/offset nuisance.
  - However, our per-row window standardization already cancels a shared offset or positive gain per 20-column window. So PCA would mostly see residual, non-shared distortions.
  - Fit PCA on the *augmented* training matrix (after the per-row standardization, StandardScaler and clip). Then the leading components reflect the variance we expect at test time, rather than variance seen only in the clean data.
- **Kernel PCA:** at prediction time it needs a kernel evaluation against all n training points, so it is slow per sample. It is not attractive here because runtime is our secondary leaderboard metric.
- **Random projections:** they preserve distances, not class structure. With 360 features they offer no runtime benefit worth the accuracy risk.
- **ICA / PLS:** I found no HAR-specific evidence in this session.
- **Order of steps:** all linear projections (PCA/LDA/PLS/RP) must come *after* the per-row window normalization. A projection mixes columns across windows, so the per-window invariance can no longer be applied afterwards.

### Gaps
- I found no paper reporting accuracy or robustness under *cross-device* shift for PCA/LDA/AE-reduced HAR features.
- No verified UCI-HAR numbers for kernel PCA, random projection, ICA, PLS or denoising AEs (the Springer chapter was paywalled).
- No controlled study using the same classifier on all 561 features vs a reduced set was found.

## Q2. Domain-invariant projections (TCA, CORAL, subspace alignment, DICA, SSA): which work with 2 source domains and a single unseen-domain sample?

### Takeaway
- **CORAL and TCA need target-domain data**, which we cannot use (no test-set statistics, one row at a time). They are only usable in a source-only form.
- **DICA (Muandet et al. 2013)** is the method designed for unseen domains: it is fitted only on source domains and applied to new ones.
- **SSA** can also be fitted on source "epochs" (here, the two devices plus augmented copies) and applied as a fixed projection.
- I found no HAR cross-device evidence for DICA or SSA.

### Cited Findings
- **CORAL (Sun, Feng, Saenko, AAAI 2016):**
  - It is unsupervised and aligns second-order statistics of the source and target distributions without target labels.
  - Linear CORAL whitens the source features and re-colors them with the **target** covariance, then trains the classifier. It therefore requires target covariance. — [arXiv:1511.05547](https://arxiv.org/pdf/1511.05547); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/10306)
  - The extensions (CORAL-LDA, Deep CORAL) are covered in [arXiv:1612.01939](https://arxiv.org/pdf/1612.01939v1.pdf).
- **TCA (Pan, Tsang, Kwok, Yang, IEEE TNN 22(2):199-210, 2011):**
  - It learns transfer components in an RKHS that minimize MMD between the source and target distributions, using unlabeled target data.
  - A semi-supervised variant also uses label information.
  - The abstract claims "out-of-sample generalization", but the target domain is still part of fitting. Experiments cover WiFi localization and text, not HAR. — [IEEE Xplore](https://ieeexplore.ieee.org/document/5640675); [PDF](https://home.cse.ust.hk/~jamesk/papers/tnn11.pdf)
- **DICA (Muandet, Balduzzi, Schölkopf, ICML 2013):**
  - It is a kernel method that learns a transformation minimizing dissimilarity across *training* domains while preserving the input-output relationship.
  - It targets domain generalization to previously unseen domains, with no test-domain data in training.
  - It is backed by a learning-theoretic bound, and the authors say it generalizes or relates to KPCA, TCA and COIR. — [PMLR v28](https://proceedings.mlr.press/v28/muandet13.html); [arXiv:1301.2115](https://arxiv.org/abs/1301.2115v1)
- **SSA (von Bünau, Meinecke, Müller, ICA 2009; PRL 103:214101):**
  - It assumes non-stationarity lives in a linear subspace and estimates a projection onto the stationary sources, defined by constant mean and covariance across epochs.
  - Restricting a BCI to SSA's stationary sources can significantly increase performance.
  - SSA has also been applied to domain adaptation. — [Springer LNCS 5441](https://rd.springer.com/chapter/10.1007/978-3-642-00599-2_1); [Wikipedia: Stationary subspace analysis](https://en.wikipedia.org/wiki/Stationary_subspace_analysis); [arXiv:1110.0593](https://ar5iv.arxiv.org/html/1110.0593)
- **CORAL in HAR:** CORAL has been used for *cross-user* (not cross-device) wearable HAR as a baseline that aligns covariances. — [arXiv:2403.15424](https://arxiv.org/html/2403.15424v1)
- **Cross-device HAR adaptation:** work in this area (e.g., VaCDA) is evaluated on cross-device heterogeneity, but in a target-adaptive setting. — search result [arXiv:2304.06489](https://arxiv.org/pdf/2304.06489v1.pdf) (not opened)

### Inferences
- **What fits our constraint (fit on 2 sources, apply to 1 row):**
  - DICA, SSA with devices as epochs, and a "source-only CORAL" fit this constraint.
  - Source-only CORAL means whitening each training device to a common covariance at training time. At test time it cannot be done per device without target statistics, so I am not sure it helps at all.
  - Standard CORAL, TCA and subspace alignment (which needs target PCA bases) are excluded.
- **Two domains are very few** for DICA/SSA to find a reliably invariant subspace. Synthetic devices from our gain/offset augmentation could act as extra "domains" or epochs. That is an untested idea of ours, not a cited method.
- **Overlap with our preprocessing:** our per-row window standardization already enforces exact invariance to a shared offset and positive gain per window. That is the same kind of nuisance these projections would try to remove. Their likely added value is limited to shifts *not* of that form (e.g., per-feature gains within a window, nonlinear distortion).

### Gaps
- No published HAR application of DICA or SSA was found. Two-domain behaviour is unstudied in what I read.
- I did not verify DICA's runtime cost per test sample. It is a kernel method, so I would expect prediction to scale with the number of training points, as for kernel PCA. This is unverified.

## Q3. Does dimensionality reduction before a tree ensemble help or hurt? PCA + raw features?

### Takeaway
Grinsztajn et al. (NeurIPS 2022) show that trees depend on the original feature basis. Randomly rotating the data (which a PCA projection effectively does) reverses the ranking so that rotation-invariant ResNets beat trees. Replacing raw features with PCA components before HGB is therefore likely to hurt. Appending a few components to the raw features is the safer variant, but I found no cited evidence that it helps.

### Cited Findings
- Grinsztajn, Oyallon, Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022 D&B):
  - **§5.4 (Finding 3):** the datasets were Gaussianized and randomly rotated. Random rotations reverse the performance order: neural networks move above trees, and ResNet (the only rotation-invariant model tested) moves above FT-Transformer. The authors conclude that rotation invariance is not desirable for tabular data, because the original basis carries information. — [ar5iv 2207.08815](https://ar5iv.labs.arxiv.org/html/2207.08815); [arXiv](https://arxiv.org/abs/2207.08815)
  - **§5.3 (Finding 2):** a GBT's accuracy holds up after removing about half of the features by random-forest importance. MLP-like models are less robust to uninformative features, while trees handle them. Dropping uninformative features therefore helps neural nets more than trees. — [ar5iv 2207.08815](https://ar5iv.labs.arxiv.org/html/2207.08815)

### Inferences
- **HGB:** our features (means, energies, frequency bins) are meaningful axes. Projecting onto PCA axes is a rotation, which by Grinsztajn §5.4 should hurt trees. Feature *selection* (keeping axes) is more tree-friendly than *projection*.
- **LogisticRegression:** it is a linear model, so with full-rank PCA its predictions are unchanged in principle. With truncated PCA it acts as a regularizer. Fit LogReg's own L2 penalty first; PCA is unlikely to beat a tuned C. This is inference, not cited.
- **PCA appended to raw features:** it gives trees diagonal splits they otherwise approximate in a staircase. Worth one ablation, but it adds features and therefore runtime.

### Gaps
- No HAR-specific study of PCA vs raw features for gradient boosting was found.
- No cited study on "raw + PCA components" for boosted trees was found in this session.

## Q4. Inference speed: single-row latency of HGB / LightGBM / XGBoost vs features and trees; sklearn overheads; ONNX Runtime, treelite, lleaves

### Takeaway
- Tree-ensemble latency scales with the number of trees and their depth, not much with the number of features. Reducing 360 features to fewer will barely speed up HGB's tree traversal.
- Our ~7 ms per row in sklearn is most likely dominated by per-call overhead (Python, input validation, thread start-up). This is an inference, not measured.
- Compiled predictors report single-row latencies in the ~10-50 µs range (lleaves benchmark).
- For LogReg (0.4 ms), the dot product over 360×6 values is trivial, so latency is almost all per-call overhead.

### Cited Findings
- **Bulk vs single:** scikit-learn says bulk prediction is always faster than one-at-a-time, by up to 1-2 orders of magnitude for some estimators. — [sklearn Computational Performance (1.8)](https://scikit-learn.org/1.8/computing/computational_performance.html)
- **Input validation:** sklearn validates input on each `predict` call, including a finiteness check (a full pass over the data). It can be disabled with `sklearn.config_context(assume_finite=True)`, `set_config`, or the `SKLEARN_ASSUME_FINITE` environment variable. — [same page](https://scikit-learn.org/1.8/computing/computational_performance.html)
- **Scaling with features:** prediction time is expected to increase "at least linearly" with the number of features in general. — [same page](https://scikit-learn.org/1.8/computing/computational_performance.html)
- **Scaling for tree ensembles:** "The number of trees and their depth play the most important role", and latency should scale linearly with the number of trees. — [same page](https://scikit-learn.org/1.8/computing/computational_performance.html)
- **Linear models** share the same dot-product prediction, so their latency should be equivalent. Sparse coefficients help only at high sparsity. — [same page](https://scikit-learn.org/1.8/computing/computational_performance.html)
- **Single-row fast paths:** custom `predict_single` methods that bypass sklearn's generic validation are shown for linear models. — [Max Halford blog](https://maxhalford.github.io/blog/speeding-up-sklearn-single-predictions)
- **HGB threading:**
  - HGB's Cython predictor takes an `n_threads` argument and uses OpenMP. — [predictor.py mirror](https://gitverse.ru/githubmirror/scikit-learn/content/main/sklearn/ensemble/_hist_gradient_boosting/predictor.py)
  - A maintainer notes that threading efficiency loss is inevitable for short tasks. — [scikit-learn issue #18775 (via search)](https://github.com/scikit-learn/scikit-learn/issues/18775)
  - `OMP_NUM_THREADS` can limit OpenMP threads. — [sklearn parallelism docs](https://scikit-learn.org/stable/computing/parallelism.html)
- **lleaves benchmark (project's own figures, i7-4770, NYC-taxi model):**
  - Batch size 1: LightGBM ~52 µs, Treelite ~28 µs, ONNX Runtime ~11 µs, lleaves ~9.6 µs.
  - Batch size 100: 441 / 94 / 191 / 32 µs.
  - Claimed ≥10x speed-up overall, 10-30x across models from <100 to >1000 trees.
  - LightGBM is slow because it interprets `model.txt` node by node with a generic decision function.
  - Older versions listed multiclass as unimplemented, so check the current version before relying on it for our 6-class model.
  - Sources: [lleaves PyPI 0.2.0](https://pypi.org/project/lleaves/0.2.0/); [lleaves GitHub](https://www.github.com/siboehm/lleaves); [lleaves article](http://siboehm.com/articles/21/lleaves)
- **Treelite:**
  - Treelite 4.x `treelite.sklearn.import_model()` lists `HistGradientBoostingClassifier` as importable.
  - The older `import_model_with_model_builder` was removed in 4.0.
  - Sources: [Treelite import tutorial 4.3.0](https://treelite.readthedocs.io/en/4.3.0/_sources/tutorials/import.rst.txt); [Treelite API](https://treelite.readthedocs.io/en/latest/treelite-api.html)

### Inferences
- **Where HGB's time goes:** HGB multiclass builds one tree per class per iteration, so 6 classes × n_iter trees. Per-row compute is roughly (#trees × depth) comparisons, about tens of µs at most. The observed ~7 ms is therefore almost certainly overhead. Fixes to test, in this order:
  1. Pass a contiguous float numpy array rather than a DataFrame.
  2. Set `assume_finite=True`.
  3. Limit OpenMP threads to 1 for single-row calls.
  4. Export to treelite/ONNX Runtime, or retrain as LightGBM and compile with lleaves (if multiclass is supported in the current version).
- **What actually changes HGB latency** is `max_iter`, `max_depth`/`max_leaf_nodes` and early stopping, not the feature count. Dimensionality reduction mainly speeds up *preprocessing* (the per-row standardization + scaler) and LogReg, and both are already cheap.
- **Cost of adding PCA:** a PCA projection adds a 360×k matrix multiply plus one more sklearn call per row. If not fused, it can *increase* latency through per-call overhead. Fusing all linear steps (StandardScaler → PCA → LogReg) into one precomputed weight matrix makes it essentially free.
- **ONNX:** skl2onnx support for HGB is my belief, not verified in this session.

### Gaps
- I did not find independent single-row latency numbers for sklearn HGB vs LightGBM vs XGBoost as a function of the number of features.
- I did not verify skl2onnx support for HistGradientBoostingClassifier, nor a breakdown of where the 7 ms goes. We should profile it ourselves.
- The lleaves numbers are self-reported on one machine and one regression model.

## Q5. How to report dimensionality reduction convincingly

### Takeaway
Report accuracy vs number of components alongside the raw-feature baseline, for both LODO folds and the synthetic stress test (mean and worst seed). Add explained variance and single-row latency. Grinsztajn-style "remove features or rotate, then compare models" plots are a published template for showing basis dependence.

### Cited Findings
- **Template from Grinsztajn et al.:**
  - Fig. 4: accuracy vs fraction of features removed by importance.
  - Fig. 5: removing or adding uninformative features.
  - Fig. 6: random rotation, with and without removing half the features.
  - These are compared across tree and NN models. — [ar5iv 2207.08815](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **Latency template from scikit-learn:** compare bulk vs atomic latency, vary `n_features` and model complexity (number of trees), and benchmark on your own hardware. — [sklearn Computational Performance](https://scikit-learn.org/1.8/computing/computational_performance.html)

### Inferences
- **Suggested figures:**
  1. Accuracy (LODO A→B, B→A) vs k ∈ {5 (LDA), 10, 20, 50, 100, 200, 360} for PCA, with the raw-360 baseline as a horizontal line. Do this for HGB and LogReg.
  2. The same x-axis for stress-test mean and worst-seed accuracy. Robustness, not just mean accuracy, is our concern.
  3. Cumulative explained-variance curve, fitted on augmented training data.
  4. Single-row latency (median and p95 over ≥1000 calls, single thread) vs k and vs number of trees. This should show that trees, not features, drive HGB cost.
  5. A table comparing raw, raw+PCA-k, PCA-k only, and LDA-5 appended.
- **Leakage rule:** fit every projection inside each LODO fold on the training device only, and state this explicitly.

### Gaps
- I found no HAR paper that reports accuracy-vs-components *under device shift*, so there is no external benchmark to compare against. Our own curves would be the evidence.
