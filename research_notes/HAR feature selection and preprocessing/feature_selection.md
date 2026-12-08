# Feature selection that stays reliable under domain shift (2 source devices, 360 tabular HAR features)

Scope note: these recommendations are written for OUR data: devices A (3604 rows) and B (3605 rows), 360 columns left after dropping the leaky cols 65-265, an additive offset of -12.5 on cols 15-135 of device A, the preprocessing chain (per-row median/std in 20-col windows, then StandardScaler, then clip ±10, plus gain/offset augmentation), and leave-one-device-out (LODO) accuracy of HGB 97.84/98.09 and LR 97.25/96.84. They are not based on the public UCI HAR protocol. Environment check (verified this session): scikit-learn 1.8.0 is installed. `skrebate`, `boruta` and `mrmr` packages are NOT installed (checked with `pip list`).

## Q1. Which filter / wrapper / embedded methods are stable and generalize under shift? Evidence on HAR / sensor data

### Takeaway
No source I found benchmarks MI, mRMR, ReliefF/MultiSURF, Fisher, L1, Boruta, RFE or permutation importance specifically for cross-device shift. On UCI HAR with a subject-wise split, the best-documented result is that cutting 561 features to about 100 costs about 1.7-2 pp accuracy for tree ensembles. So for us, selection is a robustness and compactness tool, not an accuracy tool. Cheap filters (Fisher/ANOVA-F, MI) and embedded L1-LR are the realistic options at 7k×360. Wrappers (RFE, Boruta) cost more and carry a larger overfitting and leakage risk.

### Cited Findings
- **HAR, subject-wise evidence (strongest found):** UCI HAR, official split (21 training / 9 test participants, "no participant occurred in both partitions"). Boruta (RF-based, up to 300 runs, 500 trees) kept 458/561 features. RF-RFE with 5-fold participant-grouped CV and the one-standard-error rule then chose 100 features (CV acc 0.9085). Test accuracy full→100: XGBoost 95.55%→93.89% (−1.66 pp), RF ≈94.0%→91.99% (≈−2 pp), RBF-SVM 67.15%→62.13%. The paper's table and text disagree on the RF full-feature value (93.96 vs 0.9403). The authors admit Boruta ran once on the whole training partition, not inside each CV fold, so their CV estimates are not fully nested. — [MDPI Appl. Sci. 16(20):10046, Boruta-RFE + SHAP](https://www.mdpi.com/2076-3417/16/20/10046)
  - Note (my judgment): the 67% RBF-SVM baseline is implausibly low for UCI HAR and suggests a tuning or scaling problem, so do not use that row as evidence.
- **Wrapper on UCI HAR with a random split:** BAROQUE (bee-swarm + multi-agent DQN, a wrapper), SVM, random 90/10 split ×4: no-FS 97.86% vs BAROQUE 97.48% (−0.38 pp). The random split means subjects leak across train and test. — [PMC8512389, Enhanced HAR via hybrid feature selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC8512389/)
- **Other UCI HAR reduction claims (weaker; protocols often not subject-wise):** ANOVA-F hybrid 561→102 features; a correlation-based wrapper reported a "95.9% reduction" of the feature space; 98.72% with 66 features (FFDRT). LASSO kept about 170/561 at the best performance in one preprint. A critique in the same literature notes "incomplete reporting of preprocessing, parameter settings, and validation procedures." — [search summary: MDPI 10046](https://www.mdpi.com/2076-3417/16/20/10046); [preprints.org 202608.2323 (sPLS-DA / LASSO)](https://www.preprints.org/manuscript/202608.2323); [Springer three-stage FS for HAR](https://link.springer.com/article/10.1007/s00607-025-01606-9); [BEEI article](https://www.beei.org/index.php/EEI/article/download/10769/4555). I did not open these papers myself; the numbers come from search snippets.
- **ReliefF / MultiSURF:** In the ReBATE benchmark (genetic simulations), "MultiSURF* performs best for explicitly identifying pure 2-way interactions, while MultiSURF yields the most reliable feature selection performance across a wide range of problem types." The scikit-learn-compatible implementation is `pip install skrebate`, with ReliefF, SURF, SURF*, MultiSURF*, MultiSURF. — [Urbanowicz et al. 2018, J Biomed Inform 85:168-188 / arXiv 1711.08477](https://arxiv.org/pdf/1711.08477); [review arXiv 1711.08421](https://arxiv.org/pdf/1711.08421); [scikit-rebate GitHub](https://github.com/aadu/scikit-rebate)
- **mRMR:** Uber (Zhao, Anand, Wang, DSAA 2019) compared 8 feature-selection methods on 1 synthetic and 3 real datasets. They extended mRMR with a non-linear redundancy measure and model-based relevance, and put mRMR into production in their marketing ML platform. — [arXiv 1908.05376](https://arxiv.org/abs/1908.05376v1); [Uber blog](https://www.uber.com/blog/research/maximum-relevance-and-minimum-redundancy-feature-selection-methods-for-a-marketing-machine-learning-platform). (The original Peng, Long & Ding 2005 TPAMI paper did not appear in my searches; cite it only after checking.)
- **Permutation importance with correlated features (sklearn docs):** When features are correlated, permuting one leaves the model access to the same information through the others, so all of them can look unimportant. The recommended fix is hierarchical clustering on Spearman rank correlation, keeping one feature per cluster. Impurity-based tree importances are biased toward high-cardinality features, and permutation importance does not have that bias. — [sklearn user guide 1.8: permutation importance](https://scikit-learn.org/1.8/modules/permutation_importance.html); [sklearn example: multicollinear features](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html)
- **Frequency-domain features shift less:** in a courier-HAR domain-generalization paper, "frequency space has a smaller distribution shift than in time-space." — [GenHAR arXiv 2605.22086](https://arxiv.org/pdf/2605.22086) (seen in a search snippet only; not read in full)
- **Most cross-domain HAR work learns invariant representations** (adversarial / meta-learning, with subject, device and placement as shift sources) rather than doing explicit feature selection. — [Invariant Feature Learning for sensor HAR, arXiv 2012.07963](https://arxiv.org/html/2012.07963.pdf); [Domain Generalization for AR via Adaptive Feature Fusion, arXiv 2207.11221](https://arxiv.org/pdf/2207.11221)

### Inferences
- **Cost ranking on 7.2k×360 (my estimate, not benchmarked):**
  - `f_classif` (ANOVA-F) is roughly milliseconds.
  - `mutual_info_classif` (kNN estimator) takes seconds.
  - L1/elastic-net `LogisticRegression(solver="saga")` takes seconds to tens of seconds per fit.
  - MultiSURF is O(n²·p): about 7.2k² pairs ×360, roughly minutes, and it should run on a stratified subsample (e.g. 2000 rows).
  - Boruta (hundreds of RF fits) and RFECV with HGB are the most expensive.
  - Inference cost after any of these is just column indexing.
- The **Fisher score** Σ_c n_c(μ_c−μ)² / Σ_c n_c σ_c² is a monotone transform of the one-way ANOVA F statistic for a fixed N and C. So `sklearn.feature_selection.f_classif` gives the Fisher-score ranking at no extra cost and can be reported as "Fisher/ANOVA-F criterion." (This is algebra, not a cited fact.)
- Our HAR features are heavily redundant (mean/std/energy/IQR of the same axis). That is why mRMR or correlation-clustered selection beats a plain top-k ranking, which tends to return near-duplicates. It also means permutation importance must be computed on correlation clusters, not on single columns.
- **Recommended main pipeline (cheap, defensible, report-friendly):**
  1. Within each training fold, run a domain-invariance screen (Q2).
  2. Run relevance plus redundancy on what is left: mRMR using an F-test or MI for relevance and |Pearson| for redundancy, OR stability selection with L1-LR (Q3).
  3. Pick k by LODO accuracy (nested).
  - Also report the embedded HGB permutation importance at the cluster level as a cross-check, not as the selector.
- **Sitting vs standing** is the main remaining error. Adding a pairwise relevance score (F or MI computed only on sitting∪standing rows) to the global ranking can protect the few features (likely gravity/angle ones) that separate these two classes and that a 6-class ranking would place low. This is a hypothesis; I have not tested it.

### Gaps
- I found no published comparison of MI vs mRMR vs ReliefF vs L1 vs Boruta under cross-device shift for smartphone HAR. Any claim about which of them is "most shift-robust" for HAR is unsupported. It has to be measured on our LODO folds.
- I did not verify cost numbers for skrebate MultiSURF on 7k rows; the estimate above is my extrapolation.

## Q2. Invariant / domain-robust feature selection: what works with only 2 domains?

### Takeaway
The principled framing is Invariant Causal Prediction (ICP): keep feature sets for which the conditional distribution of Y given X_S does not change across environments. With only 2 environments, ICP-style tests have low power and only detect shifts that actually differ between A and B. A pragmatic and defensible approach is a per-feature domain-discrepancy screen, computed **within each class** and **after** our preprocessing. It can use standardized mean difference, KS/Wasserstein distance, or a per-feature adversarial-validation AUC. Combine it with "stability across environments": features selected when selection runs on A alone and on B alone.

### Cited Findings
- **ICP:** Peters, Bühlmann & Meinshausen, "Causal inference using invariant prediction: identification and confidence intervals," JRSS-B 78(5):947-1012 (2016). It collects all models whose predictive accuracy stays invariant across settings or interventions. The causal model is in that set with high probability, and the method gives confidence intervals. — [arXiv 1501.01332](https://arxiv.org/abs/1501.01332v3); [ETH manuscript](https://stat.ethz.ch/Manuscripts/buhlmann/invariant-causal-prediction.pdf)
- **Invariant sets for covariate shift (JMLR 2018):** treats a subset of predictors as invariant when the conditional of the outcome is stable across environments, then applies covariate-shift methods on that subset. If the test tolerance δ→0 the null is accepted for all subsets and every feature is selected. — [JMLR 19 (16-432)](https://jmlr.org/papers/volume19/16-432/16-432.pdf) (seen in a search snippet only)
- **Two notions of invariance exist:** (a) the marginal P(X_j) is unchanged across domains (covariate shift), or (b) P(Y|X) is unchanged (conditional invariance). — summarized from [Xu et al. ICML 2022](https://proceedings.mlr.press/v162/xu22o/xu22o.pdf) and [JMLR 16-432](https://jmlr.org/papers/volume19/16-432/16-432.pdf) (snippets only)
- **Minimal stable variable set:** Xu et al. (ICML 2022) frame independence-driven importance weighting as feature selection under covariate shift. A minimal stable set of 5 variables gave the best covariate-shift generalization in their experiments. — [PMLR v162 xu22o](https://proceedings.mlr.press/v162/xu22o/xu22o.pdf)
- **Domain-invariant covariate selection (Di-CovSel):** picks variables that are informative but invariant to instrument and environment differences (spectroscopy). This is the closest published analogue to selecting device-invariant columns. — [Chemometrics & Intell. Lab. Syst. 2022](https://www.sciencedirect.com/science/article/pii/S0169743922000107)
- **Adversarial validation for feature removal:**
  - Train a classifier to separate domains; an AUC near 0.5 means no detectable shift.
  - A per-feature variant trains one adversarial classifier per feature and drops the high-AUC ones.
  - Uber (Pan et al. 2020) drops features iteratively by adversarial-classifier importance and notes a trade-off between better generalization and lost information.
  - A single joint classifier can catch multivariate shift that per-column checks miss.
  - No source gives a standard drop threshold.
  - Sources: [Pan et al., arXiv 2004.03045](https://arxiv.org/pdf/2004.03045); [credit-scoring adversarial validation, arXiv 2112.10078](https://arxiv.org/pdf/2112.10078); [lightweight boosting w/ adversarial validation, arXiv 2310.03778](https://arxiv.org/pdf/2310.03778); [feature-shift localization, arXiv 2107.06929](https://arxiv.org/pdf/2107.06929)
- **Invariant representation learning under domain shift:** domain-adversarial training helps, but "large domain shifts still hurt test-time performance." — [DATTA, arXiv 2411.13284](https://arxiv.org/html/2411.13284)

### Inferences (implementation for our data)
- **Run the screen on preprocessed features, not raw ones.** The −12.5 additive offset on A (cols 15-135) is mostly removed by the per-row median/std window standardization. On raw columns those 121 features would all look strongly device-discriminative. Dropping them would discard features that are only *offset-shifted*, which our preprocessing already handles. The screen should only flag shift that survives preprocessing.
- **Measure shift within class.** Marginal shift between A and B confounds device shift with class-prior differences. Per feature j, compute
  `D_j = mean_c |μ_{A,c,j} − μ_{B,c,j}| / pooled_sd_{c,j}` (class-conditional standardized mean difference),
  and/or `KS_j = mean_c KS(X_{A,c,j}, X_{B,c,j})` (`scipy.stats.ks_2samp`), or a 1-D Wasserstein distance. A per-feature adversarial AUC within class is equivalent in spirit: `roc_auc_score(device, x_j)` folded to max(AUC, 1−AUC) for each class, then averaged.
- **Invariance criterion with only 2 domains:** rank features by a combined score, `relevance_j` (F or MI) penalised by `D_j`, or use a hard screen (e.g. drop the top 10-20% by D_j, or drop when the within-class AUC > 0.6). These thresholds are my suggestions, not literature values, so treat them as a hyperparameter chosen by nested LODO.
- **ICP-lite with 2 environments:** for each candidate feature (or small set), fit a simple model on A∪B and test whether the residuals / per-class score distributions differ between A and B (e.g. a two-sample test of per-device accuracy or log-loss). With 2 environments and about 3.6k rows each, these tests have plenty of power for gross shift. But ICP's guarantees only cover shifts that are present between A and B. A third (test) device can shift features that are invariant between A and B. State this limitation in the report.
- **Augmentation interaction:** our training augmentation (random gains/offsets) already enforces gain/offset invariance in the model. The screen should therefore mostly target non-affine shift, such as spectral or noise-floor differences. Compute D_j on un-augmented preprocessed data.
- **Self-check that the screen works:** after selection, a joint adversarial classifier (HGB predicting device from the selected, preprocessed features, cross-validated) should show a lower AUC than with all 360 features, while LODO accuracy should not drop. Report both numbers.
- **Risk:** some device-discriminative features may also be the most class-informative ones (e.g. the sitting/standing gravity features). Only drop a feature when relevance does not justify it, which means using a penalised or combined criterion rather than a pure drop.

### Gaps
- I found no study applying ICP or adversarial-validation feature removal to smartphone HAR with 2 devices. Its effect on our LODO accuracy is unknown until tested.
- I found no literature threshold for per-feature domain AUC, standardized mean difference or KS for dropping a feature.

## Q3. Stability selection and selection-stability metrics (Kuncheva, Nogueira): how to use and report

### Takeaway
Use stability selection (Meinshausen & Bühlmann 2010) with an L1/elastic-net logistic regression on many half-subsamples, stratified by device and class. Keep features whose selection frequency is ≥ π_thr (0.6-0.9). Report the Nogueira Φ̂ stability (with a CI) of whichever selector is used, across subsamples **and** across devices (A-only vs B-only selection). Φ̂ > 0.75 is "excellent" and < 0.4 is "poor."

### Cited Findings
- **Stability selection error bound:** E(V) ≤ q_Λ² / ((2π_thr − 1)·p), where V is the number of falsely selected variables, q_Λ the average number selected per subsample, p the number of variables, and π_thr ∈ (0.5, 1]. The bound requires an exchangeability assumption. One cited default is π_thr = 0.9 with q chosen so that E(V) ≤ 1. Shah & Samworth (2013) show the bound is conservative and holds for Complementary Pairs Stability Selection (CPSS) for any number of pairs B, even B=1. CPSS also gives bounds for π < 0.5. — [Meinshausen & Bühlmann 2010, JRSS-B 72:417-473 (PDF)](https://stat.ethz.ch/Manuscripts/buhlmann/stability.pdf); [arXiv 0809.2932](https://pdf.arxiv.org/pdf/0809.2932); [auto threshold calibration, arXiv 2505.22012](https://arxiv.org/pdf/2505.22012). The formula came from secondary snippets; check the constant against the original before quoting it.
- **Nogueira, Sechidis & Brown (JMLR 18(174), 2018)**, read from the PDF this session:
  - The estimator is Φ̂(Z) = 1 − [ (1/d) Σ_f s_f² ] / [ (k̄/d)(1 − k̄/d) ], with s_f² = M/(M−1)·p̂_f(1−p̂_f). Here p̂_f is the selection frequency of feature f over the M selected sets, d the number of features, and k̄ the average subset size.
  - It meets all 5 desirable properties: fully defined, monotone, bounded, maximum iff all sets are identical, and corrected for chance (E[Φ̂|H0] = 0).
  - Its minimum is −1/(M−1), so it is asymptotically bounded below by 0.
  - When the subset size is constant, it **equals Kuncheva's (2007) index** (and Wald et al. 2013, nPOG). It costs O(M·d) instead of O(M²·d) for pairwise measures.
  - It equals Fleiss' kappa as an inter-rater agreement.
  - The paper gives asymptotically normal approximate CIs (Corollary 8), a test of whether Φ is above a threshold, and a two-sample test comparing two selectors.
  - Interpretation scale (borrowed from Fleiss): > 0.75 is excellent agreement beyond chance, < 0.4 is poor.
  - Sources: [JMLR 17-514 abstract](https://jmlr.org/papers/v18/17-514.html); [PDF](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
- At least 15 stability measures were in use by early 2018. Nogueira showed that none of the earlier ones satisfied all 5 properties. An R implementation is available (`stabm::stabilityNogueira`). — [stabm docs](https://search.r-project.org/CRAN/refmans/stabm/html/stabilityNogueira.html)

### Inferences (how to do it here)
- **Stability selection recipe:**
  1. Draw B = 50 complementary pairs, i.e. 100 half-samples of the A∪B training rows. Stratify on (device, class) so that every subsample contains both devices.
  2. On each half-sample, fit `LogisticRegression(penalty="l1", solver="saga", C=C0, max_iter=...)` (or `penalty="elasticnet", l1_ratio=0.5` to keep groups of correlated features) on the preprocessed data.
  3. Mark feature j as selected if any class coefficient |β_{c,j}| > 0.
  4. Choose C0 so that q (the average number selected) gives the target E(V). For example p = 360 and π_thr = 0.8 give E(V) ≤ q²/216, so q ≈ 15 gives E(V) ≤ ~1. That is far fewer features than we likely need. Report the bound but select k by nested LODO, and present the frequency threshold as the "selection criterion."
  5. Multinomial L1 with saga on 3.6k×360 should take seconds per fit. This is unverified; time it.
- **Cross-environment stability (our 2-domain substitute for ICP):** run the same selector on A only and on B only. Report the Kuncheva index between the two sets (for equal-size sets of k out of d with overlap r: KI = (r·d − k²)/(k(d − k))), which is Nogueira's Φ̂ with M = 2. Note that M = 2 gives no useful CI. Then use the subsample-level Φ̂ and its CI for the main stability claim.
- **Writing Φ̂ in numpy** (no extra dependency):
  ```python
  def nogueira_stability(Z):            # Z: (M, d) binary selection matrix
      M, d = Z.shape
      p = Z.mean(0); kbar = Z.sum(1).mean()
      s2 = M / (M - 1) * p * (1 - p)
      return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d))
  ```
- **Report:** a table of selector × {Φ̂ over subsamples with its 95% CI, KI(A-only vs B-only), number of features k, LODO accuracy A→B and B→A, joint adversarial AUC}. This directly gives the report's "feature selection criteria" plus evidence that the criteria are stable.

### Gaps
- I did not confirm the exact constant in the Meinshausen-Bühlmann bound against the original paper text (it came from secondary snippets).
- I have not timed saga L1-multinomial on our data.

## Q4. Selection bias / leakage: Ambroise & McLachlan 2002; nested selection with leave-one-device-out

### Takeaway
If features are selected on data that is also used to estimate error, the estimate is optimistically biased, and with many features this can be by 10+ pp. Selection must be refit inside every training fold. With LODO, that means fitting the full pipeline (preprocessing, invariance screen, selector, model) on A only and scoring on B, then the reverse. Any hyperparameter (k, π_thr, the discrepancy threshold) has to be tuned either within the training device or reported transparently as a 2-fold choice.

### Cited Findings
- **Ambroise & McLachlan (PNAS 99(10):6562-6566, 2002):** selecting genes on the same samples used to estimate error gives an optimistically biased estimate. With SVM-RFE:
  - On the colon data (n=62, p=2000), external test error stayed above 15% for every subset size (best 17.5% at 26 genes).
  - The estimated bias was 10-15% for colon and 2-3% for leukemia.
  - Fisher's rule with forward selection gave leave-one-out with internal selection (CV1IE) of 6.5% (colon, 3 genes) and 0% (leukemia), vs about 15% and 5% with 10-fold external CV.
  - On **permuted labels**, CV1IE was near zero for 128 genes, while external CV10E and .632+ stayed at 0.40-0.45, which is the no-information rate.
  - Their fix is CV *external* to selection (selection repeated in each training fold). Internal CV "does not suffice." They prefer 10-fold over LOO (LOO is more variable), or the .632+ bootstrap.
  - Sources: [PMC124442](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442)
- The HAR Boruta-RFE study above is an example of partial leakage: Boruta ran once on the whole training partition, so its CV estimates are "not fully nested." — [MDPI 10046](https://www.mdpi.com/2076-3417/16/20/10046)

### Inferences (correct protocol for our setup)
- **Outer loop = LODO (2 folds).** For fold "train A → test B":
  1. Fit StandardScaler, the invariance-screen statistics, the selector, k and the model on A only. Our per-row window standardization is stateless per sample, so it cannot leak.
  2. Score on B exactly once.
  3. Repeat for B → A.
  4. Never compute D_j, the stability frequencies or the F/MI ranking on A∪B before LODO.
- **Problem with 2 domains:** the cross-domain invariance screen needs both domains, but inside an outer LODO fold only one device is available for training. Options:
  - (a) Inside the training device, use pseudo-domains: split A into chunks, e.g. by recording session or subject if any ID is available, or by contiguous time blocks. This is weak.
  - (b) More honestly: report that the invariance screen *cannot* be validated without leakage with 2 devices. Evaluate it with LODO in which the screen is computed on A∪B ("transductive") and label that number as optimistic, OR leave it out of the LODO estimate and only claim it as a prior/robustness heuristic.
  - (c) Make the screen data-independent: a fixed rule known a priori, e.g. "drop the leaky cols 65-265," which came from data inspection. (Note: that decision itself was made on A∪B. It is justified by a detected artifact, not by optimizing accuracy, which keeps the bias small, but it should be disclosed.)
- **Tuning k / thresholds:** nest an inner CV within the training device (e.g. `StratifiedKFold(5)` on A). Better, treat the inner split as "device-like" by using augmented gain/offset-perturbed copies of the validation fold to mimic device shift. Report the outer LODO number as the generalization estimate.
- **sklearn mechanics** (sklearn 1.8 installed; APIs known with high confidence but not re-read this session):
  - `Pipeline([("prep", RowWindowStandardizer()), ("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=k)), ("clf", ...)])` is fitted per fold, with `cross_validate(pipe, X, y, groups=device, cv=LeaveOneGroupOut())`.
  - For inner tuning, wrap with `GridSearchCV(pipe, {"sel__k": [...]}, cv=StratifiedKFold(5))` as the estimator inside `cross_validate`.
  - Augmentation must happen only on training rows, inside `fit` (a custom transformer or sampler), never before splitting.
- **Sanity check (after Ambroise & McLachlan):** run the full LODO pipeline on permuted labels. Accuracy should be about chance (1/6 ≈ 16.7%, or the majority-class rate). Anything higher means leakage.

### Gaps
- No source I found addresses nested selection when the outer CV has only 2 groups. The options above are my reasoning.
- I don't know if our data has subject or session IDs that could serve as inner pseudo-domains.

## Q5. Expected effect of feature selection on accuracy/robustness for HAR with ~300-600 features

### Takeaway
Under honest subject-wise evaluation, reducing UCI HAR from 561 to about 100 features cost about 1.7-2 pp accuracy for XGBoost and RF. With a random split, a wrapper lost 0.38 pp. Large "gains" reported elsewhere mostly come from non-subject-wise splits. At our 97-98% LODO, the realistic expectation is that selection is accuracy-neutral to slightly negative (about 0 to −2 pp). The defensible benefits are a smaller model, interpretability, removing shift-prone or leaky features, and possibly lower variance on a new device.

### Cited Findings
- 561→100 (Boruta → RF-RFE), subject-wise test: XGB −1.66 pp, RF ≈ −2 pp. — [MDPI 10046](https://www.mdpi.com/2076-3417/16/20/10046)
- Wrapper (BAROQUE), SVM, random 90/10: 97.86 → 97.48 (−0.38 pp). — [PMC8512389](https://pmc.ncbi.nlm.nih.gov/articles/PMC8512389/)
- Reported reductions to 66-170 features with 95-98.7% accuracy in other UCI HAR papers. Their evaluation protocols are often not subject-wise or not fully reported, so they are not directly comparable. — [MDPI 10046 (discussion of prior work)](https://www.mdpi.com/2076-3417/16/20/10046); [preprints.org 202608.2323](https://www.preprints.org/manuscript/202608.2323)
- Selecting on the same data used for evaluation can inflate accuracy by 10-15 pp in high-p, low-n settings (Ambroise & McLachlan), so unreported nesting is a plausible source of optimistic HAR numbers. — [PMC124442](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442)
- A minimal stable variable set gave the best covariate-shift generalization in Xu et al. (ICML 2022), which supports the idea that fewer, invariant features can help under shift. That evidence is non-HAR. — [PMLR v162 xu22o](https://proceedings.mlr.press/v162/xu22o/xu22o.pdf)

### Inferences
- Our models are already at about 97-98% LODO with 360 features. HGB handles irrelevant features well, and L2-LR is regularized. Expect selection to matter more for LR (sparsity, less overfitting to device-specific columns) than for HGB.
- **Reasonable search grid:** k ∈ {30, 60, 100, 150, 200, 360}, plus an invariance-screen on/off ablation. Report LODO accuracy for each fold separately (A→B, B→A) plus their mean. With only 2 test folds, a difference below about 0.3-0.5 pp (≈10-20 samples out of 3.6k) is probably noise. Report McNemar's test on the paired predictions per fold rather than claiming gains. (The threshold is my judgment.)
- **Inference speed:** every method here reduces to column indexing plus the same classifier at test time, so per-sample prediction stays fast. Fewer features slightly speeds up HGB and LR.

### Gaps
- I found no HAR study reporting cross-*device* (as opposed to cross-subject) accuracy before vs after feature selection. The effect on an unseen third device cannot be predicted from the literature.
- I could not verify the 98.72%/66-feature (FFDRT) or the 102-feature ANOVA results from their primary sources; they came from search snippets.
