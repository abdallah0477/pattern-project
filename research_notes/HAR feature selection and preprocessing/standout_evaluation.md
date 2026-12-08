# Evaluation, analysis and presentation practices that make the feature selection and preprocessing sections stand out (cross-device HAR course project)

Scope note: this builds on `reports/Cross device HAR robustness.md` (DomainBed, WILDS, Kapoor and Narayanan leakage, Dietterich McNemar, model cards are not repeated). Project facts below (offset on cols 15-135, class-dependent noise on cols 65-265, row-wise window standardization, LODO, synthetic-device stress test, McNemar, leak tests) come from the assignment brief, not from sources.

## Q1. Reporting feature selection convincingly (stability, curves, ablations, criteria, nested selection, multiple comparisons)

### Takeaway
A strong report states its selection criterion explicitly, re-runs that selection inside every LODO fold (nested), and reports (a) how stable the selected set is across folds and resamples, with Nogueira's stability measure and a confidence interval, (b) an accuracy-vs-number-of-features curve with bands, and (c) an ablation table. When many pipelines are compared, it uses a multiple-comparison procedure (Friedman/Nemenyi CD diagram or Bayesian tests) rather than picking the best of many raw numbers.

### Cited Findings
- Selection bias: when genes (features) are selected on the same samples later used for error estimation, the error estimate is optimistic. The fix is to run CV or the bootstrap outside (around) the selection step. Their example is SVM-RFE on colon cancer and leukaemia data. — [Ambroise & McLachlan 2002, PNAS 99(10):6562-6566](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442)
- scikit-learn's worked demo uses 200 samples, 10,000 random features and random binary labels. Fitting `SelectKBest(k=25)` on all data before the split gives 0.76 accuracy (chance is 0.5). Fitting it on the train split only gives 0.5, and wrapping it in a `Pipeline` under `cross_val_score` gives 0.43 +/- 0.05. Quote: "feature selection should **only** use the training data." — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- The variance of a model-selection criterion matters as much as its bias. Over-fitting the selection criterion causes performance drops "of comparable magnitude to differences in performance between learning algorithms", and common evaluation practices inherit a selection bias from it. This applies to any criterion optimized over a finite sample, not only CV. — [Cawley & Talbot 2010, JMLR 11:2079-2107](https://www.jmlr.org/papers/v11/cawley10a.html)
- Nested CV (an inner loop for tuning and selection, an outer loop for estimation) is the standard remedy for bias from CV-based tuning. — [Varma & Simon 2006, BMC Bioinformatics 7:91](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91) (not fetched in this session; well-known reference, verify before citing)
- Kalousis et al. define feature-selection stability as sensitivity of the selected features to perturbations of the training data. They build "stability profiles" per algorithm and argue these should guide the choice of selector. — [Kalousis, Prados & Hilario 2007, KAIS 12:95-116](https://link.springer.com/doi/10.1007/s10115-006-0040-8)
- Nogueira, Sechidis & Brown surveyed at least 15 stability measures (2002-2018) and proposed 5 required properties: fully defined, strict monotonicity, bounds, maximum iff all sets identical, and correction for chance. No existing measure satisfied all five. Their estimator is Φ̂(Z) = 1 − [ (1/d) Σ_f s_f² ] / [ (k̄/d)(1 − k̄/d) ], where s_f² = M/(M−1)·p̂_f(1−p̂_f) is the variance of feature f's selection indicator over M runs, d is the total number of features and k̄ is the mean number selected. It has expected value 0 under random selection and generalizes Kuncheva's index. It comes with confidence intervals, a test of whether stability exceeds a threshold, and a test comparing two algorithms. It runs in O(Md). — [Nogueira et al. 2018, JMLR 18(174)](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
- Same paper: authors warn that the multiplicity of stability metrics can create publication bias toward whichever metric flatters the method. They note that stability values are estimates and should come with uncertainty. They use Pareto fronts of stability vs. accuracy/likelihood to choose hyperparameters. They conclude "optimizing stability can be potentially achieved without significant loss of accuracy." Code: R/Matlab/Python at github.com/nogueirs/JMLR2018. — [Nogueira et al. 2018](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
- Same paper (future work): when features are redundant or correlated, per-feature stability penalizes swapping between correlated features. Group-aware measures exist (POGR, nPOGR) but do not satisfy the 5 properties. — [Nogueira et al. 2018](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
- Demšar recommends non-parametric tests: Wilcoxon signed-rank for 2 classifiers, and Friedman plus post-hoc tests for more than 2 classifiers over multiple datasets. He introduced critical-difference (CD) diagrams to display the results. — [Demšar 2006, JMLR 7:1-30](https://www.jmlr.org/papers/v7/demsar06a.html); all-pairwise extension in [García & Herrera 2008, JMLR 9](https://jmlr.org/papers/v9/garcia08a.html)
- Benavoli et al. argue for replacing NHST with Bayesian comparisons, which give posterior probabilities of "A better", "equivalent within a ROPE" and "B better". They provide the Python library `baycomp`. — [Benavoli, Corani, Demšar & Zaffalon 2017, JMLR 18(77)](https://www.jmlr.org/papers/v18/16-305.html); [baycomp](https://github.com/janezd/baycomp)
- Variance from data sampling, initialization and hyperparameter choice substantially changes benchmark conclusions. Randomizing more sources of variation gives a better estimator at a 51x lower compute cost than the ideal estimator. — [Bouthillier et al. 2021, MLSys](https://arxiv.org/abs/2103.03098)

### Inferences (applied to this project)
- **State the selection criterion as a testable rule.** For example: "Drop column block j if a classifier trained on block j alone exceeds chance on held-out devices by an amount explained by injected class-dependent noise (leak test), or if its mean shifts between devices (offset test)." The brief asks for "feature selection criteria", and a rule a grader can check beats an informal "we removed noisy features".
- **Selection stability across LODO folds.** Re-run the artifact-detection and selection procedure inside each training fold. Report Φ̂ with a 95% CI over folds plus bootstrap resamples (M ≥ 20). For dropping cols 65-265, the expected result is Φ̂ ≈ 1. Showing that it is stable, rather than asserting it, preempts the question "did you choose these columns by looking at the test device?". If selection is near-deterministic, say so and show the per-fold selection-frequency heatmap (features × folds).
- **Accuracy-vs-k curve.** Plot worst-device LODO accuracy (mean ± band over seeds/folds) against the number or fraction of retained columns. Use two orderings: (i) the chosen criterion's order, and (ii) random order as a baseline. Mark the chosen k. Use bands from fold/seed variation, not a single run.
- **Ablation table.** Each row adds or removes exactly one step: raw → drop noise block → + row standardization → + offset augmentation → + final model. Columns: mean LODO accuracy, worst-device accuracy, synthetic-stress mean and worst case, runtime. This doubles as the "preprocessing steps" description.
- **Multiple comparisons.** With fewer than ~5 "datasets" (devices/folds), Friedman/Nemenyi has low power. Present a CD diagram over folds × seeds only as descriptive support, and make paired McNemar or Bayesian signed-rank with a ROPE (for example ±0.5 pp accuracy) the main evidence. Also report how many pipelines were tried in total. Cawley & Talbot imply that the number of configurations tried matters even under CV.

### Gaps
- I found no source applying Nogueira stability specifically to leave-one-group-out or cross-device splits. Using fold-wise selections as the M feature sets is my own adaptation.
- I did not verify the exact Nemenyi critical-difference formula, or Demšar's guidance on the minimum number of datasets, from the PDF in this session.

## Q2. Robustness reporting (shift-severity curves, worst vs average, per-class, calibration under shift)

### Takeaway
Robustness papers report performance as a function of shift type and severity, aggregated against a baseline (mCE), and separate "robustness" from "accuracy" (effective robustness). Calibration (ECE) usually degrades as shift grows, so it should be reported per severity level, not once.

### Cited Findings
- ImageNet-C has 15 corruption types × 5 severity levels applied to validation images. The corruption error for each type is summed over severities and normalized by a baseline model's (AlexNet's) error on that type. mCE is the mean of these normalized errors over types. They also report "relative mCE", the degradation relative to clean error. — [Hendrycks & Dietterich 2019, ICLR](https://arxiv.org/abs/1903.12261) (formula details confirmed via secondary summaries in search results; check against the PDF before quoting)
- "Effective robustness" is out-of-distribution accuracy above the trend line fitted (on a logit scale) to OOD-vs-ID accuracy across baseline models. Across 196 models and 211 conditions, there was little transfer of robustness from synthetic to natural shifts. — [Taori et al. 2020, NeurIPS](https://arxiv.org/abs/2007.00644). Caveat: the single-ID-set version breaks down when comparing models trained on different data. — [Shi et al. 2023](https://arxiv.org/pdf/2302.01381)
- Under increasing dataset shift, calibration of all tested uncertainty methods degrades. Post-hoc temperature scaling works in-distribution but fails under shift, and ensembles are the most robust. Ideally ECE stays flat as shift grows because uncertainty rises with it. — [Ovadia et al. 2019, NeurIPS](https://arxiv.org/abs/1906.02530); [Google Research blog](https://research.google/blog/can-you-trust-your-models-uncertainty/)
- ECE (from Naeini et al. 2015) bins predictions into M equal-width confidence bins and takes the weighted average |accuracy − confidence|. Maximum Calibration Error is the worst-bin version. Reliability diagrams do not show bin counts, so counts should be reported alongside. — [Guo et al. 2017, ICML](https://proceedings.mlr.press/v70/guo17a.html)

### Inferences (applied to this project)
- **Tabular "ImageNet-C" analogue.** Define shift families that mirror the hidden-device risk: (1) additive offset on cols 15-135 at magnitudes 0, 0.5, 1, 2, 4 × the observed between-device offset std; (2) per-channel gain/scale; (3) additive noise; and (4), as a negative control, re-injected wrong-class noise on the dropped cols. Plot accuracy against severity for each pipeline. Report a normalized error per family, analogous to mCE, with the raw-feature baseline as the normalizer (the "AlexNet" role).
- **Show the invariance claim as a flat line.** Row standardization should give an exactly flat curve for the offset family, since the exact invariance argument predicts zero change. Gain and noise families should show measured degradation. A flat curve for the offset family alongside a falling baseline curve is the most persuasive single figure for the preprocessing section.
- **Worst case next to mean.** For the synthetic-device stress test, report mean, worst case and 5th percentile over seeds, plus the worst LODO device. Per-class recall per held-out device, as a heatmap, shows whether some activities (for example static postures) collapse under shift.
- **Calibration.** Report ECE (15 bins, with counts) per severity level and per held-out device. If the model is linear or logistic, this is cheap. Ovadia et al. predict that ECE will rise with severity, and showing whether row standardization prevents that is a genuine finding.
- The effective-robustness idea is too heavy for a course report with few models. At most, plot LODO accuracy against in-device CV accuracy for all candidate pipelines and note which ones sit above the trend.

### Gaps
- I found no published HAR-specific corruption benchmark with standard severity levels in this session. Severity scales must be justified from the observed device offset statistics.
- I did not fetch Hendrycks & Dietterich's PDF directly to confirm the relative-mCE definition.

## Q3. Interpretability that fits feature selection and preprocessing

### Takeaway
Compute importances on held-out-device data, not training data. Group correlated features into families before permuting, because single-feature permutation understates importance under collinearity and forces extrapolation. Treat t-SNE/UMAP before/after plots as illustrations, not evidence.

### Cited Findings
- In scikit-learn's multicollinearity example, a random forest with about 97% test accuracy has permutation importances that suggest no feature matters. Permuting one feature lets the model "get the same information from a correlated feature". The remedy is hierarchical clustering (Ward) on Spearman-correlation distance, then keeping one feature per cluster (or permuting clusters). The final recommended plot uses the test set. — [scikit-learn example](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html)
- Permute-and-predict importance (Breiman VI, PDP, ICE) can be highly misleading with dependent features, because permutation creates off-manifold points where the model must extrapolate. The authors recommend conditional or refit-based alternatives ("at least one more model"). — [Hooker, Mentch & Zhou 2021, Statistics and Computing 31:82](https://arxiv.org/abs/1905.03151)
- t-SNE equalizes cluster density, so cluster sizes are not meaningful. Distances between well-separated clusters "may mean nothing". Results depend on perplexity and vary between runs, so multiple perplexities should be shown. — [Wattenberg, Viégas & Johnson 2016, Distill](https://distill.pub/2016/misread-tsne/)

### Inferences (applied to this project)
- **Grouped importance by feature family.** Define groups such as {offset block 15-135}, {noise block 65-265}, {clean block}, or sensor/axis/statistic families if the column semantics are known. Compute grouped permutation importance (permute the whole block jointly) on the held-out device in each LODO fold, and report mean ± sd across folds. Two results to show: before dropping, the noise block has large importance on in-device CV but small or negative importance on held-out devices, which is a leakage signature. After preprocessing, importance is distributed over physically meaningful families.
- **Drop-group-and-refit** (retrain without the group) is the "one more model" variant Hooker et al. favour. It is essentially the ablation table from Q1, so presenting it as importance analysis is cheap.
- **SHAP.** If used, compute it on held-out-device rows and aggregate |SHAP| by group. I did not verify SHAP-specific grouping guidance in this session, so state this as a method choice rather than a cited practice.
- **Embedding figure.** A 2-panel UMAP or t-SNE coloured by device, before and after row standardization, is a good oral-discussion visual: devices should separate before and mix after. Pair it with a quantitative check, such as a domain classifier that predicts device from features (accuracy near chance after preprocessing), or silhouette by device vs by activity. Also show at least 2 perplexities and seeds, per Wattenberg et al.

### Gaps
- I did not fetch primary SHAP sources (Lundberg & Lee 2017), and I found no source specifically on grouped SHAP for time-series window features.
- The "domain classifier accuracy" check is my suggestion. I did not find a citation for it in this session, though it is related to the domain-adversarial literature.

## Q4. Reproducibility artifacts graders value

### Takeaway
Graders and reviewers reward an end-to-end pipeline object fitted only on training folds, a single seed source, splitter seeds fixed for paired comparisons, a checklist-style statement of splits and preprocessing, and tests that regenerate the headline numbers.

### Cited Findings
- Practical rules: "Always split the data into train and test subsets first, particularly before any preprocessing steps", and "Never include test data when using the `fit` and `fit_transform` methods". Use `Pipeline` so CV refits preprocessing per fold. For reproducibility, avoid `random_state=None` and create one `RandomState` at the top of the program. Pass integers to CV splitters so that fold-by-fold comparisons between estimators are valid. — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- REFORMS has 32 items in 8 modules, built by consensus among 19 researchers across fields, for use by authors, referees and journals. It covers data, preprocessing, leakage, metrics and reproducibility. — [Kapoor et al. 2024, Science Advances 10(18):eadk3452](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361); [REFORMS site](https://reforms.cs.princeton.edu/)
- The NeurIPS 2019 reproducibility program had three components: a code submission policy, a community reproducibility challenge, and the ML reproducibility checklist. The checklist covers split information, preprocessing, hyperparameter ranges and selection method, number of runs, and error bars. — [Pineau et al. 2021, JMLR 22(164)](https://jmlr.org/papers/v22/20-303.html); [Checklist v2.0 PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
- Nogueira et al. release code for all experiments to enable reproducible research. This is the norm for JMLR-style method papers. — [Nogueira et al. 2018](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)

### Inferences (applied to this project)
- Add a one-page REFORMS-style appendix table covering the items relevant to preprocessing and selection (train/test separation, preprocessing fitted where, selection performed where, number of configurations tried, seeds, metric definitions), with a pointer to the code or test for each item.
- Pytest tests that assert the invariance property hold today (`src/` and `tests/` are untracked in git status). Examples: `f(x + c) == f(x)` to 1e-12, and that dropped columns never reach the model. Also add one "regenerate headline table" script whose output CSV hash or values are checked. This lets the oral discussion answer "how do you know?" by running a test.
- An experiment log (CSV or JSONL with one row per run: config hash, seed, fold, metrics, runtime) makes the "number of pipelines tried" disclosure in Q1 honest and cheap.

### Gaps
- I found no published rubric from Cairo University or this course describing how reproducibility is weighted. The value graders place on it is inferred from general ML reviewing norms.

## Q5. Common mistakes in these sections (what to avoid)

### Takeaway
The recurring errors are all forms of test information reaching preprocessing or selection, plus over-claiming from a single best run. Each has a direct, citable demonstration.

### Cited Findings
- Feature selection on all data before splitting inflated accuracy from 0.5 to 0.76 on pure noise. — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html); the original demonstration is in [Ambroise & McLachlan 2002](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442)
- Fitting scalers, imputers or PCA on all data leaks information. Normalization statistics must come from the train subset only. — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- Reporting the best of many configurations evaluated with the same CV gives an optimistically biased estimate (selection bias from over-fitting the model-selection criterion). — [Cawley & Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html)
- Single-run comparisons ignore variance from data sampling, initialization and hyperparameter choices, which can flip conclusions. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Picking whichever stability metric flatters your method is a recognized bias. — [Nogueira et al. 2018](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
- Interpreting permutation importance under correlated features, or reading cluster sizes and distances from t-SNE, leads to wrong conclusions. — [scikit-learn example](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html); [Hooker et al. 2021](https://arxiv.org/abs/1905.03151); [Wattenberg et al. 2016](https://distill.pub/2016/misread-tsne/)
- Post-hoc calibration tuned in-distribution does not hold under shift. — [Ovadia et al. 2019](https://arxiv.org/abs/1906.02530)

### Inferences (applied to this project)
- **Transductive or row-wise subtlety.** Row-wise window standardization uses only the row itself, so it has no fitted parameters and cannot leak across rows. State this explicitly, because graders who know the "fit the scaler on train only" rule may otherwise flag it. Any per-device normalization fitted on test-device rows is a different, transductive case and must be labelled as such.
- **Artifact discovery as selection.** Spotting the noise block by inspecting all data, including the test device if available, is itself a selection step. Either show that the detection rule fires identically when run on training devices only (the fold-wise stability from Q1), or disclose it.
- Do not report a single "best window width" number from McNemar sweeps without disclosing the number of widths tried. Use Holm correction or a Bayesian ROPE across the sweep.
- Do not tune the synthetic-stress severity until your method looks good. Fix the severity grid in advance from observed device statistics and say so.
- Do not present a UMAP "devices mixed after preprocessing" plot as proof. Pair it with a quantitative domain-classifier or LODO number.

### Gaps
- I found no empirical survey quantifying how often these mistakes occur in student reports specifically. The list above comes from methodological papers and library documentation, not from studies of grading.
