# Stand-out Strategy for a Robust Cross-Device HAR Course Project (leaderboard, report, oral)

Scope: Cairo University Pattern Recognition project. 70% hidden-test leaderboard (accuracy first, runtime second), 30% report + oral. Data: devices A and B, 561 precomputed features, 6 classes, a 121-feature contiguous block with an additive offset of about +12.5 on A vs B. Naive cross-device accuracy is about 17%; offset-aware handling is about 94%. The hidden test set is probably a new device.

Research was run on 2026-12-07 with about 15 web search/fetch calls. Items marked "Inference" are my own reasoning and are not sourced.

---

## 1. Rigorous evaluation practices that impress reviewers

### Takeaway
The strongest signal of rigor is a **domain-aware validation protocol defined before modelling**: leave-one-device-out (train on A, test on B, and the reverse), with model selection done only on that score. Add a synthetic device-shift stress test, ablations, repeated runs with CIs, McNemar tests between final candidates, and a leakage/reproducibility checklist. DomainBed showed that model selection in DG is non-trivial and changes conclusions. Kapoor & Narayanan showed leakage is widespread.

### Cited Findings
- Gulrajani & Lopez-Paz argue that "a domain generalization algorithm without a model selection strategy should be regarded as incomplete." Their DomainBed testbed has 7 multi-domain datasets, 9 algorithms and 3 model-selection criteria. With careful tuning, plain ERM beats the then state of the art on average. — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434), ICLR 2021 ([ICLR page](https://iclr.cc/virtual/2021/poster/2998))
- A follow-up (Li, Gouk, Hospedales, "Finding lost DG") argues that **domain-wise cross-validation** is a better model-selection objective than instance-wise validation. It also says DomainBed's hyper-parameter search was limited by compute. — [arXiv 2202.00563](https://arxiv.org/pdf/2202.00563v1.pdf)
- WILDS (Koh et al., ICML 2021), 10 datasets: standard training gives substantially lower OOD than in-distribution performance on every dataset, and existing shift-handling methods do not close the gap. Report ID and OOD numbers side by side. — [arXiv 2012.07421](https://arxiv.org/abs/2012.07421); [PMLR](https://proceedings.mlr.press/v139/koh21a.html)
- Dietterich (1998, Neural Computation 10(7):1895-1923):
  - The paired t-test on 10-fold CV has elevated Type I error.
  - **McNemar's test has low Type I error.** It is the recommended test when each algorithm can be run only once.
  - 5x2cv is recommended when an algorithm can be run about 10 times, and it is slightly more powerful than McNemar.
  - [PDF](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)
- Kapoor & Narayanan (Patterns 2023): leakage affects at least 294 papers across 17 fields, and the authors call this a lower bound. In civil-war prediction, once leakage was fixed, complex ML models were no longer substantively better than logistic regression. They propose "model info sheets" (modelled on model cards) that justify the absence of each of 8 leakage types. — [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [project page](https://reproducible.cs.princeton.edu/); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048v1)
  - Leakage types named on the project page: (1) no clean train/test separation, (2) illegitimate features, (3) test set not from the distribution of interest. The other 5 are in the paper. — [reproducible.cs.princeton.edu](https://reproducible.cs.princeton.edu/)
- ML Reproducibility Checklist (Pineau et al., NeurIPS 2019 program). It asks for a clear model/algorithm description, dataset statistics, train/val/test splits, exclusions, and preprocessing. It sits alongside a separate ML Code Completeness checklist. — [JMLR 22 (2021)](https://jmlr.org/papers/v22/20-303.html); [checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf); [NeurIPS 2022 checklist guidelines](https://neurips.cc/Conferences/2022/PaperInformation/PaperChecklist)
- HAR-specific precedent for this kind of evaluation:
  - **Stisen et al., SenSys 2015**, "Smart Devices are Different": 36 smartphones/smartwatches from 13 models and 4 manufacturers. Sensor and device heterogeneity measurably degrades HAR accuracy, and they propose a clustering-based mitigation. They released the HHAR dataset on UCI. — [DOI 10.1145/2809695.2809718](https://www.doi.org/10.1145/2809695.2809718); [UCI HHAR](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition)
  - **HAROOD** (Lu, Zhu, Wang): a DomainBed-style OOD benchmark for sensor HAR with 6 datasets and 16 algorithms, covering cross-person / cross-position / cross-device / cross-time. Arxiv versions disagree: v1 lists cross-dataset instead of cross-device. — [arXiv 2512.10807](https://arxiv.org/abs/2512.10807v2)
  - Smartphone HAR DA/DG benchmark (Scientific Data 2024). — [PMC11531562](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11531562/)

### Inferences
- With only 2 devices, LODO gives just 2 folds (A→B, B→A). That variance estimate is weak, so it is worth adding:
  - **Synthetic device-shift stress tests**: apply a random per-block offset, gain and noise to the held-out device, repeat over many seeds, and report mean ± CI and worst-case accuracy.
  - **Subject-grouped splits inside each device**, if subject IDs exist, so identity is not leaked.
- The stress test also works as a **robustness benchmark table**: methods as rows, shift severity as columns. This directly approximates the likely "new device with unknown offsets/gains" scenario.
- Ablations to show:
  - no handling (about 17%) vs offset subtraction vs per-device standardization vs per-sample block normalization vs dropping the block;
  - each with and without the other feature blocks.
  - The 17% to 94% jump is a striking headline figure for the report.
- Avoid leakage. Fit scalers, feature selection and hyper-parameter search inside each LODO fold. Never estimate normalization statistics using the held-out device's labels.
- Report Wilson or bootstrap CIs on accuracy. Run McNemar for the final 2-3 candidates on the same held-out predictions.

### Gaps
- I did not fetch the full Kapoor & Narayanan text, so the full list of 8 leakage types is not reproduced here.
- I did not verify the current (2026) NeurIPS checklist wording. The cited versions are 2019-2022.

---

## 2. Interpretability and analysis that stands out

### Takeaway
**Adversarial validation**, i.e. a domain classifier that predicts the device from the features, is the cleanest way to *discover* shift-sensitive features empirically rather than by eye. Show that its AUC drops toward 0.5 after normalization. Pair it with feature importances, a before/after embedding plot, and a per-class confusion analysis.

### Cited Findings
- How adversarial validation works:
  - Label train rows 0 and test (or other-domain) rows 1, then train a classifier.
  - AUC around 0.5 means the distributions are indistinguishable. Higher AUC means shift.
  - The classifier's feature importances point to the drifting features, which become candidates for removal or correction.
  - The training rows most test-like can serve as a validation set.
  - [KDnuggets 2016](https://www.kdnuggets.com/2016/10/adversarial-validation-explained.html); [KDnuggets 2020](https://www.kdnuggets.com/2020/02/adversarial-validation-overview.html); [The Kaggle Book ch. 8](https://packtpub.com/en-au/product/the-kaggle-book-9781801817479/chapter/designing-good-validation-8/section/using-adversarial-validation-ch08lvl1sec43)
- Industrial use: Uber used adversarial validation for concept drift in user-targeting systems. — [arXiv 2004.03045](https://arxiv.org/pdf/2004.03045)
- Caveat: the usual approach can give false-positive conclusions. A 2023 paper proposes comparing against a random-guessing baseline with a statistical test. — [arXiv 2310.03778](https://arxiv.org/pdf/2310.03778); [Springer chapter](https://unpaywall.org/10.1007%2F978-3-031-40283-8_29)

### Inferences
- Run adversarial validation on A vs B:
  - **Before handling**: the 121-block should dominate importance and AUC should be near 1.0.
  - **After handling**: AUC should fall toward 0.5.
  - This gives a quantitative "we removed the device signature" claim and can surface *other* weakly shifted features that the 121-block hides.
- Plot per-feature |mean_A − mean_B| / pooled std along the 561 feature index. The contiguous block should appear as a plateau, which is a strong figure.
- Show t-SNE/UMAP coloured by device and, separately, by activity, before and after normalization. Before: clusters separate by device. After: clusters separate by activity.
- Run permutation importance on the *cross-device* validation set rather than in-domain. It measures what helps generalization, not what helps memorization.
- Confusion-matrix failure analysis: in UCI-HAR-style data, sitting vs standing is classically confused.

### Gaps
- I did not fetch primary sources for SHAP (Lundberg & Lee 2017) or UMAP (McInnes 2018) in this session. Cite them from their papers directly.
- The claim that the 561 features match the UCI HAR (Anguita et al. 2013) layout is an inference from the feature count and was not verified here. Check the feature names.
- The sitting/standing confusion is from memory and was not verified here.

---

## 3. Engineering polish (Docker, infer.py, HF Spaces, model cards)

### Takeaway
Ship a slim, pinned, non-root Docker image and a fast `infer.py` that loads the pipeline once. Package preprocessing and model as a single sklearn `Pipeline`, so normalization cannot be forgotten at inference. Deploy a Gradio Space with CSV upload and include a model card that states the cross-device limitations.

### Cited Findings
- Common Dockerfile advice for Python (third-party sources; docs.docker.com was not in the results):
  - multi-stage builds;
  - a `python:*-slim` base;
  - a non-root `USER`;
  - copying `requirements.txt` before the code for layer caching;
  - `PYTHONUNBUFFERED=1`;
  - a pinned base tag, `.dockerignore`, and a healthcheck.
  - [testdriven.io](https://testdriven.io/blog/docker-best-practices/); [Snyk](https://snyk.io/blog/best-practices-containerizing-python-docker)
- Hugging Face and sklearn:
  - The **skops** library can push sklearn models to the Hub.
  - It offers a `.skops` format as a safer alternative to pickle.
  - It can generate a model card (the README.md with metadata).
  - A Gradio Space can be created from the model page via Deploy → Spaces.
  - The Gradio dataframe component allows **CSV upload for tabular data**.
  - [skops HF Hub docs](https://skops.readthedocs.io/en/v0.6/hf_hub.html); [HF blog "Introducing Skops"](https://huggingface.co/blog/skops); [KDnuggets deployment tutorial](https://www.kdnuggets.com/deploying-your-first-machine-learning-model). These docs are for older skops versions, so check the current UI.
- Model cards (Mitchell et al., FAT* 2019) are documents shipped with a model that report its performance across groups and conditions. — [arXiv 1810.03993](https://arxiv.org/abs/1810.03993v2)

### Inferences
- The assignment requires a pickled model, so deliver `model.pkl`. Mention skops/`.skops` as a security-aware alternative in the readme as a talking point.
- `infer.py` should:
  - import only numpy, pandas and sklearn;
  - load the model once;
  - run vectorized `predict`;
  - avoid heavyweight imports such as shap or torch at inference.
- Report wall-clock inference time, since runtime is a secondary leaderboard criterion.
- Pin exact versions in `requirements.txt` that match the pickling environment. Pickles are version-sensitive.
- In the model card, under "Performance across conditions", report per-device accuracy and the stress-test curve.

### Gaps
- I did not consult the official Docker docs or the current HF Spaces docs. Verify the current Gradio/Spaces SDK specifics before deploying.

---

## 4. Novel angles for the research track (and what already exists)

### Takeaway
Instance/batch normalization against domain shift is well established:
- AdaBN for DA, 2016;
- RevIN for time-series forecasting, 2022;
- tabular test-time adaptation, 2024-2025;
- certified robustness to brightness/contrast (offset/gain) in images (TSS).

I found **no** work giving provable invariance to *per-feature-block additive offsets/gains* on **precomputed tabular HAR features**, nor a calibration-shift robustness benchmark for tabular HAR. These look like plausibly novel, scoped contributions, but novelty is not confirmed.

### Cited Findings
- **AdaBN** (Li et al. 2016; Pattern Recognition 2018) replaces source BN statistics with target-domain statistics. It is parameter-free and based on the hypothesis that domain knowledge lives in BN statistics while label knowledge lives in the weights. — [arXiv 1603.04779](https://arxiv.org/pdf/1603.04779); [PKU page](https://www.icst.pku.edu.cn/struct/Projects/AdaBN.html)
- **RevIN** (Kim et al., ICLR 2022) normalizes each instance by its own mean/std and then de-normalizes, to handle shifting statistics in forecasting. A 2026 paper reports ablations finding several RevIN components redundant or harmful. — [ICLR page](https://iclr.cc/virtual/2022/poster/6034); [GitHub](https://github.com/ts-kim/RevIN); [arXiv 2603.11869](https://arxiv.org/abs/2603.11869)
- **Tabular test-time adaptation**:
  - **AdapTable** (NeurIPS 2024): a per-sample uncertainty calibrator plus a batch-level label-distribution handler. — [arXiv 2407.10784](https://arxiv.org/html/2407.10784v4)
  - **FTAT** (AAAI 2025): image TTA methods that rely on augmentation work poorly on tabular data. — [arXiv 2412.10871](https://arxiv.org/abs/2412.10871)
  - **OT3A** (ICML 2026 listing): online tabular TTA with high-confidence pseudo-labels. — [ICML 2026](https://icml.cc/virtual/2026/71457)
  - None of these targets strict single-sample adaptation.
- **Certified robustness to transformations**:
  - TSS certifies robustness to brightness, contrast, translation and blur in images. — [arXiv 2002.12398](https://ar5iv.arxiv.org/html/2002.12398)
  - Invariance-aware randomized smoothing (Schuchardt & Günnemann) builds certificates for models invariant by design (translation/rotation). — [arXiv 2211.14207](https://arxiv.org/pdf/2211.14207v2.pdf)
  - An invariance-robustness trade-off has been reported. — [arXiv 2103.02695](https://arxiv.org/pdf/2103.02695)
- **HAR heterogeneity**:
  - Stisen et al. proposed clustering-based mitigation. — [DOI](https://www.doi.org/10.1145/2809695.2809718)
  - A 2025 review covers ML for HAR under data heterogeneity. — [arXiv 2403.15422](https://arxiv.org/pdf/2403.15422)
  - Adaimi & Thomaz propose a distribution-shift DG benchmark for HAR. — [UT Austin TR](https://users.ece.utexas.edu/~ethomaz/papers/tr3.pdf)

### Inferences (candidate proposals, from most to least defensible)
1. **Invariance-by-construction to per-block affine calibration.**
   - Suppose a device applies x_block → a·x_block + b, with a scalar (or diagonal) a > 0 and b unknown.
   - Then per-sample within-block standardization, (x − mean_block(x)) / std_block(x), is *exactly* invariant to a scalar a and b. This is a deterministic certificate (a proof, not smoothing).
   - For pure additive offsets, centering alone suffices. Within-block differences and ratios are invariant in the same way.
   - Contribution: a formal statement plus an empirical cost (accuracy lost by discarding block-level mean/scale information) compared with methods that are not certified.
   - Distinguish it from TSS, which is probabilistic and image-domain, and from RevIN, which is temporal and forecasting-oriented.
2. **Data-driven feature-group discovery.**
   - Recover calibration blocks automatically, without prior knowledge of the 121-block.
   - Method: cluster features by the device-shift signature (the vector of between-device mean differences and std ratios), or by change-point detection on the adversarial-validation importance profile.
   - Then apply group-wise instance normalization.
   - Evaluate by recovery of the known block and by downstream LODO accuracy.
3. **Calibration-shift robustness benchmark for tabular HAR.**
   - Take UCI HAR / HHAR-style feature sets and define a protocol of synthetic per-block offset/gain/noise shifts at graded severities, plus real cross-device splits.
   - Report accuracy-vs-severity curves for ERM, per-device standardization, instance normalization, AdaBN-style statistic replacement, and TTA methods.
   - The idea is the same as HAROOD/WILDS, but for *calibration* shift on *precomputed* features.
4. **Single-sample TTA.** Use one unlabeled test vector to estimate the block offset, for example by projecting onto the training manifold or via a likelihood under a class-conditional density, and compare against AdapTable/FTAT. This is the riskiest of the four: a single sample confounds class signal with offset.

### Gaps
- My novelty check was limited to a few searches. I did not search Google Scholar exhaustively for "group-wise instance normalization tabular", "feature-group normalization domain shift", or "sensor calibration invariant HAR features". Do a dedicated literature search before claiming novelty.
- I did not verify whether HAROOD includes synthetic calibration-shift scenarios.

---

## 5. Leaderboard tactics

### Takeaway
Select models and hyper-parameters on the **cross-device / stress-test score, never on in-domain CV**. Prefer handling that is invariant by construction over learned corrections tuned to the specific A–B offset. Ensemble diverse, individually robust models. With only 2 domains, favour simple, well-regularized models, consistent with DomainBed's finding that well-tuned ERM is hard to beat.

### Cited Findings
- Tuned ERM matched or beat specialized DG algorithms on average in DomainBed. Model selection strongly affects DG results. — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
- Domain-wise cross-validation is argued to be a better selection objective than instance-wise. — [arXiv 2202.00563](https://arxiv.org/pdf/2202.00563v1.pdf)
- In Kaggle practice, adversarial validation is used to build a test-like validation set and to drop drifting features. — [Kaggle Book ch. 8](https://packtpub.com/en-au/product/the-kaggle-book-9781801817479/chapter/designing-good-validation-8/section/using-adversarial-validation-ch08lvl1sec43); [KDnuggets](https://www.kdnuggets.com/2020/02/adversarial-validation-overview.html)
- Standard training's OOD performance is substantially below its ID performance (WILDS), so in-domain CV accuracy overestimates the leaderboard. — [arXiv 2012.07421](https://arxiv.org/abs/2012.07421)

### Inferences
- **Do not hard-code +12.5.** A new device will probably have a different offset, and possibly gains on other blocks. Use per-sample or per-test-batch statistics instead:
  - If infer.py receives the whole test file, estimating the device's per-block mean/std from the unlabeled test batch is a legitimate, AdaBN-style transductive step. Confirm with the TA that it is allowed.
  - Otherwise, per-sample block centering is the safe fallback.
- Also apply defensive normalization to *other* blocks in case the new device shifts them. The stress test quantifies how much accuracy this costs when no shift exists.
- **Train-time augmentation**: randomly offset and scale each feature block during training so the model learns invariance. This is cheap and complementary to normalization.
- **Ensemble**: e.g. logistic regression / linear SVM plus LightGBM or ExtraTrees plus an MLP, all on normalized inputs, combined by soft voting. Check that the ensemble beats its members on LODO *and* on the stress test.
- Use the A+B pooled model for the final submission, after selecting hyper-parameters via LODO.
- Runtime: linear models and small tree ensembles predict 561-dimensional data in milliseconds. Avoid kNN over the full training set at inference.

### Gaps
- I did not fetch specific Kaggle winning write-ups (e.g., competitions with train/test shift) for concrete quotes. The Kaggle Book and KDnuggets cover the general practice.
- It is unknown whether the hidden test file contains a single device (which enables batch statistics) or mixed devices. Ask the course staff.
