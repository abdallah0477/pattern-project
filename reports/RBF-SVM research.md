# RBF-SVM for cross-device HAR: literature and practice review

Scope: how to build the strongest RBF-kernel SVM for our setting (360 features after leak removal, two training devices, an unseen test device, augmented training sets of about 11–14k rows, and single-sample prediction where latency is graded). No experiments were run for this note. Statements are tagged **[verified]** when they were checked against the cited source during this review. **[unverified]** marks recollection or inference that still needs checking. Untagged engineering advice is my own reasoning.

Note on versions: we run scikit-learn 1.8. The current online docs are for 1.9.x, and there `SVC(probability=...)` is **deprecated** (removal planned for 1.11) in favour of `CalibratedClassifierCV(SVC(), ensemble=False)` [verified, SVC API page]. On 1.8 it still works, but the 1.9 pattern avoids a later rewrite.

---

## Executive summary: top 8 recommendations (ranked by expected impact for us)

1. **Tune on the right objective.** Run grid search with leave-one-device-out folds (A→B, B→A). Only the training fold gets augmented, and augmented copies of validation rows never leak into training. Choose (C, γ) on a combined score, e.g. mean of clean LODO accuracy and stressed LODO accuracy. Clean CV accuracy alone tends to pick a γ that is too large and brittle under noise.
2. **Centre the γ grid on the data scale, not on generic defaults.** After StandardScaler and clipping, sklearn's `gamma='scale'` = 1/(n_features·Var(X)) ≈ 1/360 ≈ 2.8e-3. Search γ ∈ 2^[-15 … -3] (≈3e-5 to 0.125) and C ∈ 2^[-3 … 13] (≈0.125 to 8192) with step 2^2 (coarse, about 9×8 points), then 2^0.5 around the best cell (Hsu, Chang & Lin). Our noise stress tests inflate squared distances by roughly 2·360·σ², so expect the robust optimum to sit at **smaller γ** than the clean optimum.
3. **Use virtual-support-vector (VSV) training instead of blindly augmenting every row.** Train on clean A+B, take the support vectors, apply our gain/offset/noise augmentations only to them, and retrain (Schölkopf, Burges & Vapnik 1996; DeCoste & Schölkopf 2002). Training cost drops a lot. Compare against full augmentation, which is our current pipeline.
4. **Control the number of support vectors, because it sets latency.** Prediction cost is O(n_SV · d). Record `n_support_.sum()` for every grid cell and choose the cheapest model within about 0.3 pp of the best robust score. Larger C (up to the plateau) and smaller augmented sets give fewer SVs.
5. **Replace `clf.predict` with a hand-written float32 numpy decision function** using precomputed ‖sv‖² and a dense SV × 15 pairwise-weight matrix. With a few thousand SVs this should take well under 1 ms. Check it against `clf.decision_function` on 1,000 rows. Also benchmark ONNX: skl2onnx lists SVC as supported [verified], but skl2onnx is **not installed** in our env (checked) and would have to be added.
6. **Keep OvO (libsvm's native scheme), use `decision_function_shape='ovr'` only for output shape, leave `break_ties=False`, and look at the sit/stand binary sub-problem on its own.** OvO already trains a dedicated sit-vs-stand machine (Hsu & Lin 2002 recommend OvO for SVMs). Plot its margin distribution and try a two-stage model (6-class SVM, then a specialist sit/stand SVM with its own C and γ).
7. **For ensembling with HGB, calibrate with `CalibratedClassifierCV(..., method='sigmoid', ensemble=False)` on LODO folds,** or ensemble on decision values or ranks instead of probabilities. Do not use `probability=True` scores as if they agreed with `predict`, because they can disagree [verified, sklearn docs].
8. **Report like a study, not a leaderboard:** C–γ heatmaps (clean vs stressed side by side, with n_SV contours), accuracy-vs-noise-level curves for SVM vs HGB, learning curves, McNemar tests and bootstrap CIs vs HGB, a latency breakdown, and an approximate-kernel (Nyström) Pareto plot of accuracy vs latency.

Secondary: test a Laplacian kernel (L1 distance) as a robustness variant against spikes. Use the same γ-grid logic, but the scale becomes 1/E‖x−x'‖₁.

---

## Q1. Hyperparameter search

**Ranges and procedure.** Hsu, Chang & Lin's guide recommends "exponentially growing sequences of C and γ … (for example, C = 2^-5, 2^-3, …, 2^15, γ = 2^-15, 2^-13, …, 2^3)". It recommends a loose grid first, then a finer grid (their example uses step 2^0.25) around the best cell, then retraining on the full training set. For large data it suggests tuning on a random subset [verified, guide.pdf, last updated 2025]. sklearn's RBF-parameters example notes that "a log grid from 1e-3 to 1e3 is usually sufficient". It also shows that good models lie on a **diagonal** of the C–γ plane, and that for intermediate γ the score plateaus once C is large because the SV set stops changing. In that case it advises the smaller C because it is cheaper to fit [verified, sklearn example]. The diagonal behaviour is analysed theoretically by Keerthi & Lin (2003) [unverified details].

**Our concrete grid.** Features are standardized, so ‖x−x'‖² ≈ 2·360 = 720 for unrelated points. γ·720 should land roughly in [0.1, 10], which gives γ ≈ 1.4e-4 to 1.4e-2. That is why the γ range below is centred on 2^-8.5 ≈ 2.8e-3.
- Coarse: log2 C ∈ {-3, -1, 1, 3, 5, 7, 9, 11, 13} (9 values) × log2 γ ∈ {-15, -13, -11, -9, -7, -5, -3} (7 values) = 63 cells × 2 LODO folds = 126 fits. Run them in parallel with `n_jobs=16`.
- Fine: ±1 in log2 around the best cell with step 0.5 (5×5 = 25 cells).
- Gamma heuristics to include as reference points: sklearn `'scale'` = 1/(n_features·X.var()) [verified, SVC API]. The **median heuristic**, σ = median pairwise distance and γ = 1/(2σ²), is usually credited to Jaakkola, Diekhans & Haussler (1999, ISMB, Fisher-kernel paper) and analysed by Garreau, Jitkrittum & Kanagawa (2017, arXiv:1707.07269) [unverified attribution details]. Compute it on a 2,000-row subsample. It should land near `'scale'` for standardized data.
- Score: mean LODO accuracy under (a) clean, (b) our stress suite. Choose by (a+b)/2 or by "best (b) subject to (a) within 0.3 pp of max". Report both.

**Other parameters** (all [verified] from sklearn docs unless noted):
- `class_weight`: our classes are near-balanced, so `None` is fine. `'balanced'` rescales C per class. A heavier weight on sit/stand is a valid experiment but rarely helps accuracy when the classes are balanced.
- `tol` default 1e-3. Keep it. Looser tolerances (1e-2) speed up the coarse grid. The docs quote libsvm: with a loose tolerance, `shrinking=False` may be faster. Otherwise keep `shrinking=True`.
- `cache_size` default 200 MB. The docs recommend 500–1000 MB when RAM allows. Use 2000 for 12k-row fits, since the kernel matrix at 12k rows in float64 is about 1.15 GB.
- Fit time "scales at least quadratically with the number of samples and may be impractical beyond tens of thousands of samples" [verified]. At 11–14k rows we are inside the feasible range, but each fit is non-trivial. This is another argument for VSV training (Q2).
- **OvO vs OvR**: SVC always trains n(n−1)/2 = 15 OvO classifiers. `decision_function_shape='ovr'` only reshapes the decision output, and `predict` still uses OvO voting [verified]. Hsu & Lin (2002, IEEE TNN 13(2)) found OvO among the most practical multiclass schemes for SVMs.
- `break_ties=True` makes `predict` equal the argmax of the OvR-shaped decision function, at "relatively high computational cost" [verified]. With 6 classes, vote ties are rare. Keep it False and, in the custom predictor, break ties by summed confidence for free.

## Q2. Robustness to device shift and sensor noise

**Noise injection = regularization.** Training with additive input noise is, to first order, equivalent to Tikhonov regularization (Bishop 1995, *Neural Computation* 7(1)). For an RBF-SVM it acts like smoothing the decision function, which is roughly equivalent to reducing γ. So augmentation and smaller γ partly substitute for each other. The grid must be re-tuned **after** augmentation, not copied from a clean-data search.

**Virtual support vectors.** Schölkopf, Burges & Vapnik (1996, ICANN, LNCS 1112) proposed training an SVM, then applying the known invariance transformations only to the **support vectors** and retraining on these "virtual SVs". DeCoste & Schölkopf (2002, *Machine Learning* 46:161–190, "Training invariant support vector machines") reported state-of-the-art MNIST error with VSVs. The reasoning: non-SVs do not affect the solution, so transforming them mostly adds training cost [paper details from recollection; venue verified by citation record, numbers unverified]. Caveat: for **noise** (as opposed to small deterministic transformations), augmented copies of non-SV points near the margin can become SVs. VSV is therefore an approximation, and we should test it directly:
- V0: clean A+B only.
- V1: our full augmentation (11–14k rows).
- V2: VSV with k ∈ {2, 4} augmented copies per SV.
- V3: VSV iterated twice.
Compare stressed LODO accuracy, n_SV and fit time. Note that the augmented set grows the SV count. Latency follows n_SV, so V2 may also be the faster predictor.

**Robust kernels.**
- *Laplacian* k = exp(−γ‖x−x'‖₁). L1 distance grows linearly, not quadratically, with a single large deviation. A spike of 10 in one standardized column contributes 100 to ‖·‖² but only 10 to ‖·‖₁, so one corrupted cell has less effect. Chapelle, Haffner & Vapnik (1999, IEEE TNN 10(5)) found Laplacian-type kernels (exp(−ρ·Σ|x_i^a − y_i^a|^b) with b = 1) much better than Gaussian on histogram features. sklearn provides `laplacian_kernel`. Use `SVC(kernel='precomputed')` or a callable. Prediction then also needs L1 distances, which are slower than BLAS dot products in numpy.
- *Chi-squared* kernels (`chi2_kernel`, `AdditiveChi2Sampler`) are defined for histogram-like **non-negative** data [inference from docs' definition]. After per-row standardization our features are signed, so χ² does not apply without an awkward shift. Not recommended.
- Our preprocessing already handles per-device gains/offsets (row-window standardization) and spikes (clip ±10). The remaining shift is mostly noise plus feature-specific distortion. Therefore smaller γ, VSV/noise augmentation and the Laplacian variant are the main levers. Kernel choice is secondary.

## Q3. SVMs on UCI-HAR (context only)

- Anguita, Ghio, Oneto, Parra & Reyes-Ortiz (2013), ESANN, "A Public Domain Dataset for Human Activity Recognition Using Smartphones": one-vs-all multiclass SVM with **Gaussian kernels**, hyperparameters selected by **10-fold CV**, **96% overall test accuracy**. The lowest recall was for **sitting (88%)**, with "a noticeable misclassification overlap" with standing [verified from the PDF].
- Anguita et al. (2012), IWAAL, LNCS 7657, pp. 216–223, "Human Activity Recognition on Smartphones Using a Multiclass Hardware-Friendly SVM": an SVM variant using fixed-point arithmetic that keeps "similar accuracy" to a standard SVM at much lower computational cost [verified from abstract]. I could not verify the exact accuracy figure or the kernel used.
- How these differ from our setup: (i) a subject-wise split of one device model, while we test across devices; (ii) all 561 features, while we drop 201 leaking columns; (iii) no synthetic corruption. Their 96% is not a target. What carries over is that sit/stand is the hard pair for SVMs too. This matches our HGB results, so the specialist sit/stand stage (Rec. 6) is the targeted fix.

## Q4. Single-sample prediction speed

**Cost model.** decision(x) = Σ_i α_i y_i k(sv_i, x) + b, evaluated for all 15 pairs at once. Shared kernel row: n_SV × d multiply-adds (e.g. 3,000 × 360 ≈ 1.1 M flops), then a (n_SV × 15) weight multiply. In optimized numpy this is microseconds to sub-millisecond. Python and sklearn validation overhead per `predict` call may dominate [unverified, so measure it].

**Fast path (recommended).**
1. Store `SV` (float32, n_SV × d), `sv_sq = (SV**2).sum(1)`, and γ.
2. Build a dense `W` (n_SV × 15) from `dual_coef_` / `n_support_` using libsvm's OvO layout. Coefficients for pair (i, j) are in `dual_coef_[j-1]` for SVs of class i and `dual_coef_[i]` for SVs of class j. Build `b` from `intercept_`. **Verify signs and order against `clf.decision_function(X, ovo shape)` to 1e-5.** The sign convention is easy to get wrong.
3. `k = np.exp(-γ*(sv_sq - 2*SV@x + x@x))`, `d = k@W + b`, then vote with ties broken by Σ|d|.
4. Fuse the preprocessing (row-window standardization, scaler, clip) into the same numpy function. Avoid pandas in the hot path, and read the CSV with `np.loadtxt` or a plain split.
5. Benchmark float32 vs float64. Confirm prediction agreement ≥ 99.9% on held-out data before switching to float32.

**Fewer SVs.**
- The number of SVs grows linearly with n in the noisy (non-separable) case (Steinwart 2003, JMLR 4, "Sparseness of support vector machines"). So augmentation inflates n_SV and latency. This favours VSV or fewer augmented copies.
- Larger C (up to the plateau) usually gives fewer SVs [verified, sklearn example].
- Reduced-set methods approximate the expansion with fewer synthetic vectors: Burges (1996, ICML, "Simplified support vector decision rules"), and Burges & Schölkopf (1997, NIPS 9, "Improving the accuracy and speed of support vector machines") [titles/venues from recollection, unverified]. There is no sklearn implementation. Only worth it if n_SV turns out large, e.g. above 5,000.

**Kernel approximation.** Random Fourier features (Rahimi & Recht 2007, NIPS 20) [verified] are data-independent. Nyström (Williams & Seeger 2001, NIPS 13 [unverified details]) samples basis points from the data. Yang et al. (2012, NIPS 25) [verified] show that Nyström can have much better generalization when the kernel spectrum has a large eigengap. The sklearn docs say RBFSampler "is often less accurate" than Nystroem for the same `n_components`, and advise comparing against exact kernel methods [verified]. Experiment: `Nystroem(gamma=γ*, n_components ∈ {250, 500, 1000, 2000})` followed by `LinearSVC` or `LogisticRegression`. Plot accuracy vs latency against the exact SVC. Prediction cost is m × d + m × 6, so it is only faster when m < n_SV.

**ONNX.** skl2onnx's supported-converter table lists `SVC` and `NuSVC` [verified]. onnxruntime 1.32 is installed, but skl2onnx is not. A single-row ONNX session call has its own fixed overhead, so benchmark it against the numpy path and do not assume it is faster.

## Q5. Probability outputs

- `probability=True` fits Platt scaling (Platt 1999, in *Advances in Large Margin Classifiers*, MIT Press) through an internal 5-fold CV. This makes `fit` much more expensive, and the argmax of `predict_proba` may differ from `predict` [verified, sklearn user guide]. For multiclass, libsvm combines pairwise probabilities by pairwise coupling (Wu, Lin & Weng 2004, JMLR 5). Lin, Lin & Weng (2007, *Machine Learning* 68) give a numerically robust Platt implementation [both unverified].
- The internal 5-fold split is random over rows. With augmented copies, copies of the same sample end up on both sides, so the calibration ends up overconfident. Better: `CalibratedClassifierCV(SVC(...), method='sigmoid', cv=<LODO splitter or GroupKFold on source-row ids>, ensemble=False)`. This is also the 1.9-forward-compatible API [verified].
- For HGB+SVM ensembling: (a) average calibrated probabilities with a weight tuned on LODO, or (b) stack a small logistic regression on [HGB proba, SVM OvR decision values], trained out-of-fold. Latency adds up (about 7 ms for HGB plus the SVM), so the gain must justify it. Measure it.

## Q6. Making the report stand out

- **Twin C–γ heatmaps** (clean LODO vs stressed LODO) on the same colour scale, with contour lines for n_SV and fit time. This shows the robust region moving towards smaller γ.
- **Robustness curves**: accuracy vs noise multiplier (0.1–1.0 × std), vs spike rate, and vs missing-cell rate for SVM (several γ) and HGB on the same axes.
- **Support-vector analysis**: n_SV per class and per OvO pair. The sit/stand pair should hold the most bounded SVs (α = C). Also the fraction of SVs that are augmented vs original.
- **Margin analysis**: histogram of the sit-vs-stand decision values for correct vs wrong predictions, and an accuracy-vs-rejection curve.
- **Learning curves** over the number of training rows, clean and stressed, to see whether more augmentation still helps.
- **Statistical comparison against HGB**: McNemar's test on paired predictions per LODO fold (Dietterich 1998, *Neural Computation* 10(7)) plus bootstrap 95% CIs. Demšar (2006, JMLR 7) explains why multi-dataset tests do not apply to 2 folds.
- **Latency table**: preprocessing / kernel / vote, sklearn vs numpy vs ONNX, p50 and p99 over 1,000 single-row calls.
- **Interpretation**: permutation importance on the cross-device fold, and for selected errors, the nearest support vectors (which training rows "voted").

---

## Proposed experiment list

All scored on LODO (A→B, B→A) clean + stress suite, reporting accuracy, macro-F1, sit/stand F1, n_SV, fit time and p50/p99 single-row latency.

| # | Variant | Grid / settings |
|---|---|---|
| E1 | Baseline SVC, clean training | coarse: log2 C ∈ {-3,-1,…,13}, log2 γ ∈ {-15,-13,…,-3}; add γ='scale' and median-heuristic γ |
| E2 | E1 with current augmentation | same coarse grid, then fine ±1 step 0.5 around best robust cell |
| E3 | VSV training | train E1-best, augment SVs only, k ∈ {2, 4}; 1 and 2 iterations; re-tune γ on 5×5 fine grid |
| E4 | Laplacian kernel | γ grid centred on 1/median(‖x−x'‖₁), 7 values × best C ±2 (precomputed kernel) |
| E5 | Sit/stand specialist | 2-stage: 6-class SVM → if pred ∈ {sit, stand} use binary SVM with own (C, γ), grid 5×5 |
| E6 | class_weight | None vs balanced vs {sit: 2, stand: 2} at E2-best |
| E7 | Nyström + linear | m ∈ {250, 500, 1000, 2000}, γ = E2-best, LinearSVC C ∈ 10^[-2…2] |
| E8 | Inference paths | sklearn `predict` vs numpy float64 vs numpy float32 vs ONNX (after installing skl2onnx); check exact label agreement |
| E9 | Calibration + ensemble | CalibratedClassifierCV(sigmoid, LODO/grouped cv, ensemble=False); HGB+SVM weighted average w ∈ {0, 0.1, …, 1}; stacking LR |
| E10 | Report analyses | heatmaps, robustness curves, learning curves (20/40/60/80/100% rows), McNemar + bootstrap vs HGB |

Practical notes: `cache_size=2000`, `tol=1e-3` (1e-2 for the coarse pass), `n_jobs=16` across grid cells (one SVC fit is single-threaded), fixed random seeds for augmentation, and group augmented copies with their source row in any CV.

---

## References

- Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2012). Human Activity Recognition on Smartphones Using a Multiclass Hardware-Friendly Support Vector Machine. IWAAL 2012, LNCS 7657, pp. 216–223. https://doi.org/10.1007/978-3-642-35395-6_30
- Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN 2013. https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf
- Bishop, C. M. (1995). Training with noise is equivalent to Tikhonov regularization. *Neural Computation* 7(1), 108–116. [unverified pages]
- Burges, C. J. C. (1996). Simplified support vector decision rules. ICML 1996. [unverified]
- Burges, C. J. C., Schölkopf, B. (1997). Improving the accuracy and speed of support vector machines. NIPS 9. [unverified]
- Chang, C.-C., Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM TIST* 2(3).
- Chapelle, O., Haffner, P., Vapnik, V. (1999). Support vector machines for histogram-based image classification. *IEEE Trans. Neural Networks* 10(5).
- DeCoste, D., Schölkopf, B. (2002). Training invariant support vector machines. *Machine Learning* 46, 161–190.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR* 7, 1–30.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation* 10(7).
- Garreau, D., Jitkrittum, W., Kanagawa, M. (2017). Large sample analysis of the median heuristic. arXiv:1707.07269. [unverified]
- Hsu, C.-W., Chang, C.-C., Lin, C.-J. A Practical Guide to Support Vector Classification (2003, updated 2025). https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf
- Hsu, C.-W., Lin, C.-J. (2002). A comparison of methods for multiclass support vector machines. *IEEE Trans. Neural Networks* 13(2).
- Jaakkola, T., Diekhans, M., Haussler, D. (1999). Using the Fisher kernel method to detect remote protein homologies. ISMB 1999. [median-heuristic attribution unverified]
- Keerthi, S. S., Lin, C.-J. (2003). Asymptotic behaviors of support vector machines with Gaussian kernel. *Neural Computation* 15(7).
- Lin, H.-T., Lin, C.-J., Weng, R. C. (2007). A note on Platt's probabilistic outputs for support vector machines. *Machine Learning* 68. [unverified]
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press.
- Rahimi, A., Recht, B. (2007). Random features for large-scale kernel machines. NIPS 20. https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines
- Schölkopf, B., Burges, C., Vapnik, V. (1996). Incorporating invariances in support vector learning machines. ICANN 96, LNCS 1112.
- Steinwart, I. (2003). Sparseness of support vector machines. *JMLR* 4, 1071–1105. [unverified pages]
- Williams, C. K. I., Seeger, M. (2001). Using the Nyström method to speed up kernel machines. NIPS 13. [unverified]
- Wu, T.-F., Lin, C.-J., Weng, R. C. (2004). Probability estimates for multi-class classification by pairwise coupling. *JMLR* 5. [unverified]
- Yang, T., Li, Y.-F., Mahdavi, M., Jin, R., Zhou, Z.-H. (2012). Nyström method vs random Fourier features: a theoretical and empirical comparison. NIPS 25, 476–484. https://papers.nips.cc/paper_files/paper/2012/hash/621bf66ddb7c962aa0d22ac97d69b793-Abstract.html
- scikit-learn docs: SVM user guide https://scikit-learn.org/stable/modules/svm.html ; SVC API https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html ; RBF parameters example https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html ; Kernel approximation https://scikit-learn.org/stable/modules/kernel_approximation.html
- skl2onnx supported converters: https://onnx.ai/sklearn-onnx/supported.html
