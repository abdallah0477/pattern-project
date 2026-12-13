# Ensemble member design, robust fusion and per-row test-time methods for C_ens worst-case robustness

Context (from `research/t4_robust/results/cens_weakspots.md`): C_ens = equal soft vote of RBF-SVM + XGBoost on 360 kept columns
(0-64, 266-560). p5 over corruption cells ~14-17 % vs 48-50 % for MIX2, which adds a LightGBM member that reads only
spectral columns 266-560. Both C_ens members fail *together* on axis swaps (F2) and saturation (F5), because both read the
signed, absolute-level time-domain columns 0-64 and angle columns 554-560. Columns 65-265 are forbidden.

Ranked methods (evidence strength x fit to this failure mode; detail and sources in the sections below):

1. **Feature-subset member diversity from the same families** (an XGBoost member and/or an SVM member restricted to
   sign/axis-invariant spectral columns, e.g. per-axis spectral magnitudes + f*Mag blocks, excluding 0-64 and 554-560).
   This replicates the mechanism that gave MIX2 its p5 jump without changing families. Strongest internal evidence (the
   MIX2 result); external evidence is consistent but mostly indirect (Learn++.MF, Rashomon/feature-subset ensembles,
   Ovadia ensembles-under-shift).
2. **Robust fusion with three or more members** (median or trimmed mean of probabilities, or a vote with a
   "member-disagreement" fallback). With only two members, median = mean and every fusion rule is weak, so this depends
   on 1. Sum rule is the classic robust default (Kittler 1998); product rule is fragile when one member is confidently
   wrong (inference from Kittler's sensitivity analysis plus Ovadia's "confidently wrong under shift").
3. **Per-row abstention / fallback gating** (if the full-column members disagree with the invariant member, or a cheap
   per-row out-of-range check fires, such as a saturation plateau or gravity-axis inconsistency, hand the row to the
   invariant-column member). Matches dynamic-selection literature (Cruz/Sabourin), but competence estimation needs a
   labelled DSEL set and can overfit.
4. **Test-time augmentation over device transforms** (axis permutations / sign flips applied to the raw window, features
   recomputed, predictions averaged). Plausible for F2, but it costs k x feature extraction per row, it can flip correct
   predictions (Shanmugam 2021), and I found no controlled HAR TTA evidence. Canonicalisation (rotate to a
   gravity-aligned frame before feature extraction) is the cheaper deterministic alternative, but it needs the raw signal,
   not the precomputed features.
5. **Per-member calibration under shift**: helps fusion weights only modestly. Temperature scaling fitted on clean
   data can get worse under shift (Ovadia). Calibrating before ensembling is preferred (TMLR 2025).
6. **MEMO-style single-sample entropy TTA**: not applicable as is (needs gradient-trainable parameters; SVM/XGBoost have
   none to adapt per row), and the paper reports small gains. Low priority.

---

## Q1. Does diversity via feature subsets improve robustness under shift more than it costs clean accuracy?

### Takeaway
External evidence that feature-level diversity helps under shift is real but mostly indirect (images, spurious
correlations, missing features). The most directly transferable result is Learn++.MF: random-subspace members + voting
only among members that do not use the corrupted features. For C_ens, the decisive evidence is internal: the MIX2
spectral-only member lifts p5 from ~15 % to ~49 %. An XGBoost or SVM member restricted to invariant spectral columns is
the most direct way to reproduce that inside the SVM+XGBoost identity.

### Cited Findings
- Ho's random subspace method (1998) builds members on random feature subsets and is described as a generic ensemble
  method reaching near state-of-the-art accuracy on many problems — [Wikipedia: Random subspace method](https://en.wikipedia.org/wiki/Random_subspace_method)
- Learn++.MF (Polikar et al., Pattern Recognition 2010) trains each member on a random feature subset. When features
  are missing, it classifies by voting only among members whose training subset excluded those features. This is an
  explicit robustness-to-missing-features use of random subspaces — [Polikar et al. 2010](https://users.rowan.edu/~Polikar/RESEARCH/PUBLICATIONS/pr10.pdf); [conference version, MCS 2007](https://users.rowan.edu/~Polikar/RESEARCH/PUBLICATIONS/mcs07a.pdf)
- Random Subspace Sampling (JCST 2024) fills missing values per random subspace before training base learners, as a
  way to make subspace ensembles robust to missing data — [JCST 2024](https://jcst.ict.ac.cn/fileup/1000-9000/PDF/JCST-2024-2-16-1611-472.pdf)
- A 2025 Rashomon-set ensemble paper samples equally accurate models built on different random feature subsets and
  reports greater robustness to distribution shift and unseen-data variation — [arXiv 2509.09073](https://arxiv.org/pdf/2509.09073)
- A 2022 paper argues that, because one cannot tell a priori from training data which features are spurious vs
  transferable, an ensemble capturing a *diverse set of predictive features* is the safer approach — [arXiv 2202.04414](https://arxiv.org/pdf/2202.04414v2.pdf)
- DivDis (Lee, Yao, Finn; ICML 2022 / ICLR 2023): single-solution robustness methods fail under severe
  underspecification. Learning multiple hypotheses that fit source data but disagree on unlabeled target data, then
  disambiguating with a few labels, works better (DivDis with 4 target labels beat fine-tuning methods using 128 labels in
  fully correlated settings) — [arXiv 2202.03418](https://arxiv.org/pdf/2202.03418)
- Ovadia et al. (NeurIPS 2019): across image, text, ads and genomics data, deep ensembles were the most robust method
  to dataset shift, and an ensemble of ~5 was sufficient. All methods' uncertainty degraded with shift — [Google Research blog](https://research.google/blog/can-you-trust-your-models-uncertainty/?hl=es); [arXiv 1906.02530](https://arxiv.org/pdf/1906.02530)
- A 2023 study found that attribution-based diversity is less negatively correlated with ensemble accuracy than
  prediction-based diversity, and that a loss balancing individual and ensemble accuracy gave more resilient ensembles
  under natural corruptions — summarised in search results for [arXiv 2303.09283](https://arxiv.org/pdf/2303.09283.pdf) (abstract-level only, not verified in full text)
- Counterpoint: a 2025 thesis on deep ensembles under spurious correlations finds the benefit regime-dependent — [TU Delft repository](https://repository.tudelft.nl/file/File_bfa196f2-a688-4cac-a26c-1f3f40dfc3d8?preview=1)
- Counterpoint (redundancy ceiling): ensembling a pool of tabular foundation models gave less benefit than expected
  because members were highly redundant. Stacking with a logistic-regression meta-learner improved accuracy but gave the
  worst log-loss rank (calibration destroyed) — [ICML 2026 poster](https://icml.cc/virtual/2026/71554); [arXiv 2605.18696](https://arxiv.org/pdf/2605.18696)
- TableShift (NeurIPS 2023, 15 tabular tasks): in-distribution and out-of-distribution accuracy are linearly related
  across models, and domain-robustness methods can shrink the shift gap at the cost of in-distribution accuracy — [arXiv 2312.07577](https://arxiv.org/abs/2312.07577)
- HAR invariance: the Euclidean norm of acceleration does not depend on sensor orientation and is widely used for that
  reason. Orientation-invariant transformations across five datasets cost an "acceptable" accuracy loss even though
  absolute orientation is discarded (Yurtman & Barshan). Placement robustness remains less settled — [PMC6651658](https://pmc.ncbi.nlm.nih.gov/articles/PMC6651658); [Barua et al. 2024, PMC10874570](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10874570/)

### Inferences
- C_ens's failure is a *shared-input* failure: both members read 0-64 and 554-560, so any diversity that keeps those
  inputs (different seeds, hyperparameters, random subspaces drawn from all 360 columns) will mostly fail together on
  F2/F5. Random subspaces help only if some members' subsets *exclude* the vulnerable block. Draw subspaces
  *stratified by block* (time-domain vs spectral magnitude vs f*Mag) rather than uniformly, or deliberately construct an
  "invariant-only" member. This is the Learn++.MF logic applied to a known vulnerable group.
- Concrete candidates, all within the SVM/XGBoost families:
  (a) XGB_inv: XGBoost on spectral columns 266-553 only (or only the sign-invariant subset of them).
  (b) SVM_inv: RBF-SVM on the same subset.
  (c) k random-subspace XGBoosts drawn only from 266-553.
  Expected clean cost: small, by analogy with the MIX2 LightGBM member and the TableShift ID/OOD trade-off. This must
  be measured within LODO.
- Do not assume per-axis spectral columns are *axis-permutation* invariant: they are sign-invariant (magnitudes), but
  an axis swap permutes which column holds which axis. Only the f*Mag blocks (and any axis-symmetric aggregates such as
  sum or max over axes) are permutation-invariant. A truly F2-robust member should use f*Mag columns plus
  axis-symmetrised aggregates. This is a prediction to test, not a sourced fact.
- The redundancy finding (ICML 2026) warns that adding more full-column members of the same family adds little. The
  diversity must come from inputs.

### Gaps
- I found no paper measuring random-subspace SVM or XGBoost ensembles specifically under sensor-geometry corruptions
  (axis swap, clipping). The search did not surface SVM-specific random-subspace robustness studies.
- I found no Shifts or WILDS per-model numbers for GBDT feature-subset ensembles. TableShift per-model GBDT tables were
  not retrieved.

---

## Q2. Which fusion rules are most robust when one member is badly wrong?

### Takeaway
The sum (mean) rule is the classical robust default because it is least sensitive to estimation errors. The product
rule is the most fragile: one confidently wrong member near-zeroes the true class. Median and trimmed mean add true
outlier robustness, but only with three or more members; with two members median = mean. Under shift, members become
*confidently* wrong, so confidence- or entropy-weighted fusion can amplify the wrong member. Disagreement-triggered
fallback or dynamic selection is the better per-row lever, given a member whose inputs are not affected.

### Cited Findings
- Kittler, Hatef, Duin & Matas (TPAMI 1998) derive product, sum, min, max, median and majority-vote rules from one
  Bayesian framework. Experimentally the sum rule outperformed the others, and their sensitivity analysis concluded it
  is the most resilient to estimation errors — [Kittler et al. 1998 (PDF)](https://people.cs.pitt.edu/~chang/231/y14/combineclassifier.pdf)
- The mean probability is sensitive to outliers, and the median is a more robust estimate (as noted after Kittler et
  al. 1998). The product rule "does not stand out from competitors" in general, and for two classes and two classifiers
  sum and product are equivalent — [On the Product Rule for Classification Problems, arXiv 1301.4157](https://arxiv.org/pdf/1301.4157); [arXiv 1703.06541](https://arxiv.org/pdf/1703.06541)
- Under shift, models grow *more confident while accuracy falls* ("confidently wrong") on ImageNet-C — [Google Research blog on Ovadia et al.](https://research.google/blog/can-you-trust-your-models-uncertainty/?hl=es); [UDL 2019 poster](https://www.gatsby.ucl.ac.uk/~balaji/UDL2019-benchmark-poster.pdf)
- Dynamic classifier/ensemble selection (Cruz, Sabourin & Cavalcanti, Information Fusion 2018 review) estimates each
  member's competence per test sample, usually from a local region of a labelled "dynamic selection dataset" (DSEL), and
  picks the most competent member (DCS) or subset (DES). META-DES argues that a single competence criterion is
  insufficient and meta-learns the selection — [META-DES, arXiv 1810.01270](https://arxiv.org/pdf/1810.01270); [ICPRAI 2018, arXiv 1811.10481](https://arxiv.org/pdf/1811.10481); [META-DES.H, arXiv 1811.01742](https://arxiv.org/pdf/1811.01742)
- Learn++.MF-style selection (vote only among members not using corrupted features) is a rule-based, per-row
  competence estimate that needs no labelled DSEL — [Polikar et al. 2010](https://users.rowan.edu/~Polikar/RESEARCH/PUBLICATIONS/pr10.pdf)
- Stacking (learned meta-combiner) improved accuracy but destroyed calibration in a tabular ensemble study — [arXiv 2605.18696](https://arxiv.org/pdf/2605.18696)
- Performance-agnostic fusion of probabilistic classifier outputs is studied as an alternative when member reliability
  is unknown — [arXiv 2009.00565](https://arxiv.org/pdf/2009.00565) (not read in full)

### Inferences
- With exactly two correlated members, no fusion rule fixes F2/F5: if both put mass on "sit", every rule outputs sit.
  Fusion choice matters only after Q1 adds a member with different inputs. The ranking is "add the invariant member"
  first, "choose fusion" second.
- Recommended fusion candidates to pre-register, in order:
  (i) mean of 3-4 members (SVM_full, XGB_full, XGB_inv, and optionally SVM_inv).
  (ii) median over the members' probability vectors, renormalised.
  (iii) disagreement gate: if argmax(SVM_full, XGB_full) != argmax(invariant member) and the invariant member's
  margin exceeds a threshold, use the invariant member. Otherwise use the mean.
  Avoid the product rule and entropy/confidence weighting as primary rules, because of "confidently wrong" under shift.
- Per-row reliability weighting should come from *input* diagnostics (per-row checks for clipping plateaus, axis
  inconsistency with gravity magnitude, KNN-flag counts already produced by the E3 step), not from member confidence.
  This is a learned-free analogue of Learn++.MF and DES that cannot overfit a DSEL.
- A meta-learned combiner (stacking or META-DES) trained on augmented families risks learning the specific families.
  If used, train it only on the leave-one-family-out training split.

### Gaps
- I found no study directly comparing sum, product, median and gated fusion for two-member SVM+GBDT ensembles under
  covariate corruption. The Kittler results are on clean or estimation-noise settings.
- The full text of the Cruz et al. review (exact empirical rankings of DES methods) was not retrieved.

---

## Q3. Test-time augmentation and per-row test-time adaptation for tabular/sensor features

### Takeaway
TTA is model-agnostic and per-row-compatible, but the evidence for it on HAR features is thin. It can turn correct
predictions incorrect even when net accuracy rises, and it multiplies feature-extraction cost by the number of
augmentations. MEMO-style single-sample entropy adaptation needs gradient-trained parameters, gives small gains, and
does not apply to SVM/XGBoost. For C_ens, deterministic canonicalisation or invariant features (Q1) are cheaper and
more predictable than stochastic TTA.

### Cited Findings
- MEMO (Zhang, Levine, Finn; NeurIPS 2022): for a single test point, apply several augmentations and update *all
  model parameters* to minimise the entropy of the averaged prediction. It reports 1-8 % gains over standard evaluation
  and state of the art in the single-test-point setting on ImageNet-C/R/A — [arXiv 2110.09506](https://arxiv.org/abs/2110.09506); [NeurIPS 2022 poster](https://neurips.cc/virtual/2022/poster/53550)
- MEMO supplement: entropy minimisation on a single test point generally gives only marginal gains beyond single-point
  BN adaptation — [NeurIPS 2022 supplemental](https://papers.neurips.cc/paper_files/paper/2022/file/fc28053a08f59fccb48b11f2e31e81c7-Supplemental-Conference.pdf)
- Shanmugam et al. (ICCV 2021): even when TTA gives a net accuracy improvement, it can change many correct
  predictions into incorrect ones. The outcome depends on training data, architecture and augmentation policy. A learned
  aggregation of augmentations beats a simple average — [arXiv 2011.11156](https://arxiv.org/abs/2011.11156); [ICCV paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf)
- TTA can be used with any ML algorithm on tabular data, for example by averaging predictions over noisy copies of a
  test row (tutorial, not a benchmark) — [Machine Learning Mastery](https://machinelearningmastery.com/test-time-augmentation-with-scikit-learn/)
- HAR: rotation augmentation (at *training* time) was the most consistently effective method across four inertial
  datasets (78 participants). A PatchTST ensemble paper reports that a model trained on clean data lost ~4 pp macro-F1
  under synthetic test perturbations, and that jitter and rotation were the most useful augmentations. Its augmentation
  is training-side, "test-matched", not true TTA — [arXiv 2510.21282](https://arxiv.org/html/2510.21282v1)
- Common IMU augmentations: axis permutation, Gaussian noise, time warping, scaling, rotation — [arXiv 2506.07612](https://arxiv.org/pdf/2506.07612)
- Orientation-invariant transforms and differential-quaternion frames express raw signals in an orientation-independent
  frame. Accuracy loss is acceptable across five datasets — [PMC6651658](https://pmc.ncbi.nlm.nih.gov/articles/PMC6651658)
- Mintun et al. (NeurIPS 2021): corruption error is strongly predicted by perceptual similarity between training
  augmentations and test corruptions. Schemes tuned for a benchmark degrade on new corruptions (ImageNet-C-bar) — [arXiv 2102.11273](https://arxiv.org/abs/2102.11273)

### Inferences
- TTA over the *discrete* group of axis permutations and sign flips (48 signed permutations of 3 axes, or a smaller
  plausible subset) needs the raw window, because features must be recomputed per transformed copy. If only the
  561-feature vector is available at inference, TTA reduces to permuting the per-axis feature columns, which is
  feasible for the per-axis spectral blocks (X/Y/Z groups are aligned) and for cols 0-64. Cost = k x (SVM + XGB) per row.
- Failure mode specific to HAR: averaging over all axis permutations destroys the gravity-axis information that
  separates lay from sit/stand. Lay is defined by gravity on a different axis, so a full-group TTA makes the model
  permutation-invariant and can *hurt* lay/sit/stand. This mirrors the Shanmugam "correct -> incorrect" effect. A
  canonicalisation (pick the permutation that puts gravity on the training-dominant axis, then classify once) keeps the
  information and costs 1 x inference. This is my design inference, not a sourced result.
- Saturation (F5) is not a group transform, so TTA cannot undo it. Per-row detection plus routing to spectral members
  (Q2) is the applicable fix.
- MEMO is out of scope: no differentiable parameters to adapt in SVM/XGBoost, and the gains are marginal even in its
  home setting.

### Gaps
- I found no controlled HAR study comparing TTA (or canonicalisation) against no-TTA on precomputed features.
- I found no entropy-based per-row TTA method designed for tree ensembles or kernel SVMs.

---

## Q4. Calibration of members under shift

### Takeaway
Calibration on clean data does not carry over to shift, and temperature scaling can make shifted calibration worse.
Ensembling is among the most effective calibration-robustness tools. If calibration is used, calibrate each member
before fusion. Boosted trees are typically less calibrated than bagged trees.

### Cited Findings
- Better i.i.d. calibration/accuracy does not usually translate to better calibration under shift. Temperature scaling
  often made shifted calibration worse — [UDL 2019 poster](https://www.gatsby.ucl.ac.uk/~balaji/UDL2019-benchmark-poster.pdf); [Google Research blog](https://research.google/blog/can-you-trust-your-models-uncertainty/?hl=es)
- Ensembling remains one of the most effective ways to improve calibration robustness under shift, and post-hoc
  calibration *before* ensembling works better — [arXiv 2507.07780 (TMLR 2025)](https://arxiv.org/html/2507.07780v1)
- Using different data augmentations per ensemble member improves calibration — [arXiv 2007.04206](https://arxiv.org/pdf/2007.04206)
- Bagged trees and random forests are well calibrated almost as a byproduct, boosting is not (as cited in) — [arXiv 2605.18696](https://arxiv.org/pdf/2605.18696)

### Inferences
- The C_ens SVM uses softmax of OvR scores, which is uncalibrated and on a different scale from XGBoost's softmax.
  Mean fusion then implicitly weights the sharper member. Fit per-member temperature (or Platt) on the E2
  calibration copy within each LODO fold *before* averaging, then test whether p5 changes. Expect small effects.

### Gaps
- No source found on SVM-vs-GBDT probability-scale mismatch in soft voting under shift.

---

## Q5. Evaluation without overfitting: pre-registration, sealed families, worst-case metrics

### Takeaway
Robustness gains measured on corruption families that informed the design overstate true robustness: augmentation
similar to the test corruptions inflates scores (Mintun). Model-selection protocol must be fixed in advance (DomainBed).
Seal one or more corruption families never used in design, pre-register the ADOPT rule (p5 and CVaR thresholds plus a
clean-accuracy floor), and select with leave-one-family-out.

### Cited Findings
- Augmentation-corruption similarity strongly predicts corruption error. Augmentations designed for robustness degrade
  significantly on new corruptions (ImageNet-C-bar), so caution is needed for fair robustness evaluation when
  augmentation is introduced — [arXiv 2102.11273](https://arxiv.org/abs/2102.11273); [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2021/file/1d49780520898fe37f0cd6b41c5311bf-Paper.pdf)
- DomainBed (Gulrajani & Lopez-Paz, ICLR 2021): model selection is non-trivial in domain generalisation, an
  algorithm without a model-selection criterion is incomplete, and carefully tuned ERM matches or beats state-of-the-art
  DG methods on average — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
- Domain-wise cross-validation is a better DG model-selection objective than instance-wise (Li, Gouk, Hospedales
  2022) — [arXiv 2202.00563](https://arxiv.org/pdf/2202.00563v1.pdf)
- TableShift: robustness methods often trade in-distribution accuracy for a smaller shift gap, so report both — [arXiv 2312.07577](https://arxiv.org/abs/2312.07577)

### Inferences
- Protocol recommendation:
  (1) Freeze the candidate list (Q1-Q3 variants) and the ADOPT rule in PREREG.md before running.
  (2) Hold out at least one *sealed* corruption family, ideally one structurally unlike F2/F5 (e.g. a new
  sampling-rate or orientation-drift family), never inspected during design.
  (3) Select within leave-one-device-out x leave-one-family-out: for each held-out family, choose hyperparameters and
  fusion on the remaining families only.
  (4) Report p5 and CVaR-10 % (mean accuracy over the worst 10 % of cells) with bootstrap CIs over corruption seeds and
  aug seeds, plus clean macro-F1 and per-class recall (sit/stand/lay).
  (5) ADOPT only if the lower CI bound of the p5 gain is > 0 on the sealed family *and* the clean drop is within a
  pre-set margin.
- p5 over a small number of cells is a noisy order statistic. CVaR averages the tail and is more stable. Report both
  and pre-register which one is primary.
- Selection risk specific to this project: the invariant-member idea was itself motivated by the F2/F5 diagnosis, so
  F2/F5 gains are partly "in-sample". The sealed-family result is the honest number.

### Gaps
- No source retrieved specifically on CVaR/p5 as robustness-benchmark metrics (CVaR is standard in DRO literature, but
  no citation was gathered here).

---

## Q6. Practical: XGBoost inference latency and ensemble size

### Takeaway
No published single-row latency numbers exist for Treelite or m2cgen. Published benchmarks are batch-throughput
oriented, so latency vs ensemble size must be benchmarked locally. Compiled-tree approaches (Treelite: C code,
deployable with only a C compiler) remove the XGBoost runtime dependency. Latency scales roughly linearly with total
tree count and number of SVM support vectors.

### Cited Findings
- Treelite benchmarks report predictions/sec across batch sizes vs XGBoost `Booster.predict()`, and warn of possibly
  no speedup for datasets with <30 features and few missing values — [Treelite docs benchmark](https://treelite.readthedocs.io/en/0.2/benchmark.html)
- Tree-ensemble papers usually report aggregate batch throughput and rarely single-classification latency. Treelite
  generates C source compiled to a shared library — [PACSET, arXiv 2011.05383](https://arxiv.org/pdf/2011.05383.pdf)
- Treelite's deployment target needs only a C compiler, not Treelite or XGBoost — [Treelite MLSys paper](https://mlsys.org/Conferences/2019/doc/2018/196.pdf)
- In a 2023 decision-forest platform comparison, QuickScorer had the best single-thread latency, and lleaves
  (compiled, LightGBM-only) beat Treelite on LightGBM. m2cgen was not covered — [arXiv 2302.04430](https://arxiv.org/pdf/2302.04430)

### Inferences
- Adding an XGB_inv member of 500 rounds roughly adds the cost of XGB_full. An SVM_inv adds cost proportional to its
  support-vector count x the subset dimension. A 3-4 member ensemble costs ~1.5-2x the current C_ens per row. Trimming
  XGB_inv to fewer, shallower rounds is a cheap knob.
- Exporting the trees to numpy arrays (feature, threshold, left, right, leaf value) and traversing them vectorised is
  a dependency-free option with per-row cost of O(n_trees x depth). Benchmark against `Booster.inplace_predict` with
  batch size 1 before committing.

### Gaps
- No m2cgen latency data found. No single-row latency numbers found for any library. They must be measured.
