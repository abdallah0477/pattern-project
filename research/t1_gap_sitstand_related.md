# T1 gap closure: 2c (Sitting vs Standing fixes) and 2d (Related-work numbers)

Provenance tags used below:
- **[FT]**: number read from the paper's full text (PDF or HTML) in this session.
- **[ABS]**: from the abstract or landing page only.
- **[SNIP]**: from a search snippet or secondary source; not checked against the paper.
- **[OURS]**: our own quick check on Device A / Device B, run in this session. The scripts are in the session scratchpad and are not part of the repo. T3 should re-run them properly.

---

## 2c. Sitting vs Standing (and walking vs stairs) fixes

### Why the pair is hard, and where the signal lives in our 561 features

- In the original UCI-HAR paper, sitting has the lowest recall (88%). The multiclass RBF-SVM confused 57 of 491 sitting windows with standing and 14 of 532 standing windows with sitting. Those 71 errors are about two thirds of the 107 test errors. The authors attribute the overlap to "the physical location of the device" (waist-mounted phone) and suggest new features, such as gyroscope-derived ones, as future work [FT] ([Anguita et al. 2013, ESANN, Table 4, p. 440](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)).
- **Our feature layout matches the UCI `features.txt` ordering** [OURS]. I checked a copy of the UCI file ([HF mirror](https://huggingface.co/datasets/udayl/UCI_HAR/resolve/main/features.txt)) against per-class means of our data:
  - Column 0 has mean about 0.27 on both devices, which matches `tBodyAcc-mean()-X`.
  - Column 40 on Device B is about 0.94 for all non-laying classes and -0.37 for laying, which matches `tGravityAcc-mean()-X`.
  - Columns 558-560 (0-indexed) match `angle(X/Y/Z, gravityMean)`.
  - The orientation information that separates sitting from standing therefore sits in two places. One is the **tGravityAcc block, 0-indexed columns 40-79, which lies inside the device-shifted block 15-135**. The other is the **angle() features, columns 554-560, which lie outside it**.
  - On Device B, the mean of `angle(Y,gravityMean)` (col 559) is -0.01 for sitting and 0.21 for standing. Col 41, `tGravityAcc-mean()-Y`, is 0.13 for sitting and -0.18 for standing. Getting the block-15-135 handling right therefore matters most for exactly this pair.
- Our baseline confusion [OURS] uses the per-row median-centred block 15-135 with StandardScaler and LR (C=1):
  - **A→B**: 94.34% accuracy, with 65 sit→stand and 91 stand→sit errors (156 sit/stand errors), plus 38 errors inside the dynamic classes.
  - **B→A**: 93.56% accuracy, with 191 sit/stand errors and 31 dynamic errors.
  - Sit/stand is about **75-80% of all cross-device errors**.

### Methods (what it is · reported gain · inference cost · sklearn on the 561-vector)

**1. Hierarchical static/dynamic classification (divide and conquer)**
- **What it is.** A binary gate first decides static {sit, stand, lay} or dynamic {walk, up, down}. A specialised 3-class model then handles each group.
- **Reported gains.**
  - On UCI-HAR, a scikit-learn decision-tree gate on the 561 features reached **100%** static/dynamic accuracy. Two second-stage 1D-CNNs reached **97.62%** overall. That compares with **96.37%** for the SVM of the dataset authors. Sitting recall was **92.46%**, with 37 sit→stand errors, against 88% and 57 errors in Anguita et al. [FT] ([Cho & Yoon 2018, Sensors 18(4):1055, Tables 6-7](https://doi.org/10.3390/s18041055)).
  - On OPPORTUNITY, the two-stage model scored **94.27%** against **93.27%** for an end-to-end single model, at more than twice the parameters [FT, same paper §5.2].
  - Caveat: their UCI-HAR sharpening parameters were tuned partly on split test data (§5.1), so the 97.62% is optimistic.
- **Cost.** One gate plus one sub-model per sample. With linear models this is about 2× a single LR dot-product, which is negligible.
- **sklearn.** `gate = LR().fit(X, np.isin(y,[3,4,5]))`, then `static = SVC().fit(X[s], y[s])` and `dyn = LR().fit(X[~s], y[~s])`. Route each row by `gate.predict`. The gate is near-perfect, so its errors are not the bottleneck.
- **Our check** [OURS]:
  - **Hier LR/LR**: 94.59% (A→B) and 93.67% (B→A), a gain of only +0.1 to +0.25 points.
  - **Hier LR gate + RBF-SVM static model**: **95.42% / 95.78%**, with sit/stand errors at 82 / 77.
  - The gain comes from the **non-linear static model, not from the hierarchy itself**.

**2. Pairwise sit-vs-stand specialist (one binary model applied when the main model predicts sit or stand)**
- **What it is.** A binary classifier trained only on sitting and standing rows. It overrides the main model whenever the main prediction is in {sit, stand}. This is the "expert" or "one-vs-one for the hard pair" idea. Scheurer et al. found that ensembles of domain-knowledge expert hierarchies beat one-vs-all and performed "comparably to one-vs-one" on a 17-class IMU task, at lower cost. They report Cohen's kappa, and the best 17-class result was 95.82% (multi-class GBT) [FT, tables not extracted] ([Scheurer et al. 2020, Sensors 20(4):1208](https://doi.org/10.3390/s20041208)).
- **Cost.** One extra binary model, used only on predicted-static rows.
- **sklearn.** `sp = make_pipeline(StandardScaler(), SVC()).fit(X[m], y[m])` with `m = np.isin(y,[3,4])`. At inference, `p[np.isin(p,[3,4])] = sp.predict(...)`. Tune the specialist's decision threshold with `TunedThresholdClassifierCV` (scikit-learn ≥ 1.5; confirmed importable in the local 1.8.0) using leave-one-device-out splits.
- **Our check** [OURS]:
  - **LR + LR specialist**: 95.06% / 94.26%.
  - **LR + RBF-SVM specialist**: **96.09% / 96.59%**, with sit/stand errors at 93 / 82.

**3. Gravity- and orientation-angle features**
- **What it is.** Posture is a tilt problem. Sitting and standing differ in the trunk or thigh angle relative to gravity.
  - UCI-style 561 vectors already include `tGravityAcc-*` and seven `angle(·, gravityMean)` features [FT, Anguita Table 3 lists `angle`; names verified in features.txt].
  - Del Rosario et al. learn the device's "upright" orientation during walking and use the tilt angle relative to it. This angle is invariant to how the phone sits in the pocket.
- **Reported gains** [FT] ([Del Rosario et al. 2019, Sensors 19(13):2845](https://doi.org/10.3390/s19132845)):
  - Within cohort, standing sensitivity rose from **88.29% to 89.98%** and sedentary sensitivity from **93.67% to 94.42%**.
  - In cross-cohort and re-oriented tests, standing sensitivity rose from **about 60-70% to above 80%**.
  - The largest gains are under shift, which is our setting.
- **Cost.** Zero if we reuse the existing columns. We cannot recompute new angles because we have no raw signals.
- **sklearn / our use.**
  - Do not drop columns 40-79 or 554-560.
  - Make sure the block-15-135 transform preserves the *within-row* gravity pattern. Per-row centring does: it subtracts one scalar per row.
  - Optionally, append the 7 angle features again (or their sin/cos) to raise their weight for linear models.
  - A tiny gravity-only model, for example LR on columns 40-79 (centred) plus 554-560, is a cheap sit/stand specialist to try.

**4. Class-weighting / decision-threshold (bias) tuning**
- **What it is.** Shift the sit-vs-stand decision boundary by reweighting classes or by adding a learned bias to the two logits. Cost-sensitive decision theory shows that changing costs or priors is equivalent to moving the threshold ([Elkan 2001, IJCAI](https://ijcai.org/proceedings/2001/133)) [not re-read this session; standard result].
- **Reported gain.** I found no HAR-specific number. On our data the errors are asymmetric: A→B has 65 sit→stand against 91 stand→sit. A single bias can only trade one direction for the other, and it must be tuned on A→B *and* B→A at the same time, or it will overfit to one device.
- **Cost.** One addition per sample.
- **sklearn.** Use `TunedThresholdClassifierCV` on the binary specialist, or add a hand-tuned offset to `decision_function[:, [3,4]]`. Our classes are near-balanced (A: 623 sit / 696 stand), so class weighting alone is unlikely to help.

**5. Error-correcting output codes (ECOC) / one-vs-one**
- **What it is.** Decompose the 6-class problem into many binary problems. ECOC uses redundant binary codes ([Dietterich & Bakiri 1995, JAIR](https://doi.org/10.1613/jair.105)). OvO trains one model per pair, so it includes a dedicated sit-vs-stand model.
- **Reported gain.**
  - In Scheurer et al., ECOC performed **worst for logistic regression**, and OvO did not consistently beat OvA [FT, text].
  - No HAR paper I found reports a clear ECOC gain.
- **Cost.** `code_size × n_classes` binary models. For a code size of 3, that is 18 dot products for LR, which is cheap.
- **sklearn.** `OutputCodeClassifier(LogisticRegression(), code_size=3)` and `OneVsOneClassifier(LogisticRegression())`.
- **Our check** [OURS]:
  - **OvO-LR**: 94.45% / 93.98%.
  - **ECOC-LR**: 94.70% / 94.23%.
  - Both gain under 0.7 points and **leave sit/stand errors unchanged** (149-186). Not recommended.

**6. Ensembles (stacking / soft voting)**
- **What it is.** Combine diverse base models.
- **Reported gain.** On UCI-HAR, a stacked ensemble reached **0.9562**. It did *not* beat a single linear SVM (**0.965**) and was better than every other base model [FT] ([Ravi 2020, arXiv:2009.10312, Tables I and IV](https://arxiv.org/abs/2009.10312)). Its sitting recall was still 0.89 (54 sit→stand errors).
- **Cost.** The sum of the members' costs.
- **sklearn.** `StackingClassifier` or `VotingClassifier(voting="soft")` with calibrated members.
- **Conclusion.** Not a sit/stand fix by itself. Keep it only if it wins LODO and the stress test, as the main report already says.

**7. (Found while checking) A non-linear kernel is the dominant fix on our data**
- [OURS] uses the same centring as above with `StandardScaler + SVC(kernel="rbf", C=10, gamma="scale")` on all 6 classes.
- **A→B 98.81%, B→A 98.95%.** Sit/stand errors drop from **156 → 14** and **191 → 19**. Dynamic errors drop as well, from 38 → 27 and 31 → 15.
- C=1 gives 98.00 / 98.72, and C=100 equals C=10.
- Without centring, the RBF-SVM falls to 19.5 / 18.1%, so the offset handling is still essential.
- Polynomial (degree 2) gives 94.3 / 94.1, and LR with C ∈ {0.1, 1, 10, 100} stays between 92.6 and 94.3.
- This contrasts with UCI-HAR random splits, where linear SVM and LR edge out the RBF-SVM (0.965 / 0.962 against 0.940 in [Ravi 2020](https://arxiv.org/abs/2009.10312)). The reason may be that this data or this cross-device split differs. This is not explained yet.
- **Sanity checks.**
  - There are no near-duplicate rows across devices. The nearest-neighbour distance from B to A (median 15.7 standardised) equals the A-to-A distance (15.7), and no exact matches exist.
  - Whether the two devices share subjects is unknown.
- **Robustness warning** [OURS, small stress test]. Offsets of ±k·std were added to 2 random contiguous blocks (length 20-60) outside 15-135, over 5 seeds per direction:

| Model (centred block 15-135) | k=0 | k=1 mean / worst | k=3 mean / worst |
|---|---|---|---|
| LR C=1 | 93.95 | 90.99 / 83.97 | 71.85 / 54.09 |
| RBF-SVM C=10 | **98.88** | 89.67 / 81.33 | **32.59 / 31.77** |
| LR C=1 + offset aug | 93.67 | 93.31 / 92.48 | 90.93 / 86.88 |
| RBF-SVM C=10 + offset aug | **95.88** | **95.84 / 95.37** | **94.97 / 92.26** |

  - **Reading the table.** Without augmentation, the RBF kernel is far *more* fragile than LR. With offset augmentation, RBF-SVM beats LR at every shift size. Its clean accuracy is 95.9 against 93.7, and at k=3 the mean is 95.0 against 90.9 and the worst case 92.3 against 86.9. The augmentation costs the RBF about 3 points of clean accuracy (98.9 → 95.9). A milder magnitude, or per-row block standardisation in place of augmentation, may recover part of that, which T3 should tune.
  - **Why it is fragile.** Without augmentation, the RBF distance is dominated by whichever block is shifted. For the augmentation rows, the training data was the source device plus 3 copies with 1-3 random blocks (length 10-80) anywhere in the 561 features, each shifted by U(−4, 4)·std. The augmentation and the stress test come from the same block family, so these rows flatter the augmented models.
- **Cost.** About 2,000 support vectors (n_SV = 1,964). An sklearn single-row predict took about 2 ms on this machine in one noisy timing run, roughly 10-40× the 58 µs of the folded LR. ONNX export or a numpy RBF evaluation should reduce this. T4 should measure it.

### Recommendation for T3 (try first)

1. **A non-linear static/sit-stand model, via either of two options.**
   - **(a)** A flat RBF-SVM on the centred features. This is the simplest choice and gives the best cross-device result, 98.8-99.0%.
   - **(b)** The cheaper, more conservative option: keep the fast LR as the main model and add an **RBF-SVM sit-vs-stand specialist**, applied only when LR predicts sit or stand. This gives 96.1-96.6%, and the extra cost applies only to about a third of the rows.
   - Pick by LODO **and** by the stress test. The RBF model *must* be trained with random per-block offset augmentation, or with per-row block standardisation. Without it, the k=3 stress accuracy falls to about 33%. With augmentation it holds 95.0% mean and 92.3% worst case, beating augmented LR (90.9 / 86.9).
   - The open trade-off for T3 is the augmentation magnitude: unaugmented RBF scores 98.9 clean but is fragile, while augmented RBF scores 95.9 clean and is robust.
2. **Keep and protect the gravity/angle features.** Use cols 40-79 (inside the shifted block, so the per-row correction must be right) and cols 554-560. Optionally, feed them alone to the specialist. Tune any sit/stand bias on both LODO directions at once.

Do **not** spend time on ECOC, OvO or class-weighting. On our data they leave sit/stand errors essentially unchanged.

---

## 2d. Full-text numbers for Related Work

**Stisen et al. 2015, "Smart Devices are Different" (SenSys '15, HHAR)** — [ABS]. The full text was not retrieved: the Aarhus Pure PDF and the ACM DL are behind a Cloudflare challenge, and an archived copy was not fetched.
- *Summary.* The authors recorded 9 users with 36 smartphones and smartwatches, covering 13 device models from 4 manufacturers. They show that on-device sensor heterogeneity and sensor-handling heterogeneity (sampling rate, OS-level handling) "impair HAR performances significantly". The size of the impairment varies across devices and depends on the recognition technique. They propose a clustering-based mitigation technique for large-scale deployment.
- *Numbers usable:* 36 devices, 13 models, 4 manufacturers, 9 users, pp. 127-140.
- **No quantitative accuracy drop is verified.** Do not quote any percentage until someone reads the PDF. The best route is the university library through ACM DL, DOI 10.1145/2809695.2809718, or the Aarhus copy `pure.au.dk/portal/files/93103132/sen099_stisenAT3.pdf` opened in a normal browser.
- URL: https://doi.org/10.1145/2809695.2809718

**Bento et al. 2022, Sensors 22(19):7324** — [FT] (PMC full text)
- *Summary.* The study compares TSFEL handcrafted features (with LR or MLP) against CNN and ResNet representations and hybrids on 5 public HAR datasets: PAMAP2, SAD, DaLiAc, MHEALTH and RealWorld. All were harmonised to 50 Hz and 5 classes, giving 43,511 windows. Shift increases across four settings: in-distribution (ID), unseen users, leave-one-dataset-out, and single-source-dataset. Deep models win ID, but "the situation is reversed as the distance from the training distribution increases".
- *Numbers (macro-F1, %):*
  - TSFEL+LR: ID **90.54**, unseen users 87.08, leave-one-dataset-out 71.94, single-dataset 50.97, OOD average **70.00**. This is the best OOD average of all models, despite the worst ID score.
  - CNN-base: ID 92.10, OOD average **65.34**.
  - ResNet: ID 92.46, OOD average 64.98.
  - The best hybrid (CNN-base hybrid): ID 93.48, OOD average 66.95.
  - Column assignment: the PMC table header was misaligned, so the fetch assigned columns by checking that each OOD average equals the mean of the three OOD settings. Re-check this before quoting.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9572241/

**Gulrajani & Lopez-Paz, "In Search of Lost Domain Generalization" (ICLR 2021; arXiv 2020)** — [FT] (ar5iv HTML)
- *Summary.* DomainBed reimplements 9 DG algorithms on 7 datasets, with 3 model-selection criteria. With careful implementation and model selection, plain ERM is on par with the state of the art: "Given any model selection criterion, no method improves upon the average performance of ERM in more than one point."
- *Numbers (training-domain validation, average accuracy over 7 datasets):*
  - ERM **67.0**, CORAL **67.2** (best), Mixup 67.1, MMD 66.8, DANN 66.4, IRM **66.0**, GroupDRO 65.5.
  - Caveat: this is the ar5iv rendering. Later arXiv versions add more algorithms and may shift the averages slightly, so cite the version used.
- URL: https://arxiv.org/abs/2007.01434

**Gong et al. 2022, NOTE (NeurIPS 2022)** — [FT] (arXiv v3 HTML)
- *Summary.* NOTE targets test-time adaptation on temporally correlated (non-i.i.d.) streams. It uses instance-aware batch normalisation (IABN) and prediction-balanced reservoir sampling (PBRS). It needs "only a single instance for inference", and its memory overhead is described as negligible (a 64-sample memory).
- *Numbers (average classification error %, real HAR streams, lower is better):*
  - **HARTH**: Source 62.6 · BN Stats 68.6 · TENT 64.1 · CoTTA 68.7 · LAME 61.0 · **NOTE 51.0**.
  - **ExtraSensory**: Source 50.2 · BN Stats 56.0 · TENT 56.0 · **NOTE 45.4**.
  - Key point for us: naive test-batch BN statistics are *worse than no adaptation* on both HAR datasets.
- URL: https://arxiv.org/abs/2208.05117

**Wang et al. 2023, OFTTA (Proc. ACM IMWUT 7(4), pp. 1-27, DOI 10.1145/3631450)** — [FT] (arXiv v2 HTML)
- *Summary.* OFTTA is a back-propagation-free TTA method for cross-person HAR. It combines exponential-decay interpolation of BN statistics (between source and test) with a prototype-based classifier.
- *Numbers (accuracy %, leave-one-person-group-out):*
  - **UCI-HAR**: ERM 86.28 · BN 89.04 · TENT 89.94 · SHOT 89.27 · T3A 89.36 · **OFTTA 91.26**.
  - **UniMiB-SHAR**: ERM 61.02 → OFTTA 66.86.
  - **OPPORTUNITY**: ERM 76.83 → OFTTA 77.65.
  - Mean over the three datasets: ERM 74.71 → OFTTA **78.59**.
  - In continual TTA, the mean is 56.27 → 59.04.
  - No numeric latency figure was extracted.
- URL: https://arxiv.org/abs/2310.18562

**Um et al. 2017, data augmentation for wearable sensor data (ICMI 2017)** — [FT] (ar5iv)
- *Summary.* The study classifies Parkinson's motor states (bradykinesia vs dyskinesia) from wrist accelerometer data: 25 patients, 1-minute windows, a 7-layer CNN and 5-fold CV. It evaluates jittering, scaling, rotation, permutation, magnitude warping, time warping and cropping.
- *Numbers (accuracy %):*
  - Baseline **77.54**.
  - Single augmentations: rotation 82.62 · time-warp 82.00 · permutation 81.16 · scaling 79.46 · jitter 77.52 · cropping 73.58.
  - Best combination (rotation + permutation + time-warp): **86.88**.
- Quotable caution: "scaling of the acceleration data may change their labels because some labels are differentiated by the intensity of motion."
- URL: https://arxiv.org/abs/1706.00527

**Rosenfeld, Ravikumar & Risteski, "The Risks of Invariant Risk Minimization" (ICLR 2021; arXiv 2020)** — [FT] (ar5iv)
- *Summary.* This is the first formal analysis of IRM for classification.
  - In the linear setting, the optimal invariant predictor is the global minimum of the IRM objective "if and only if E > d_e" (Corollary 5.2), where E is the number of training environments and d_e the dimension of the environmental (spurious) features. With E ≤ d_e, IRM can rely on non-invariant features (Theorem 5.1).
  - In the non-linear setting, IRM "can fail catastrophically unless the test data are sufficiently similar to the training distribution."
- *Our use:* E = 2 environments, while d_e ≥ 121 shifted features.
- URL: https://arxiv.org/abs/2010.05761

**Anguita et al. 2013, "A Public Domain Dataset for HAR Using Smartphones" (ESANN 2013, pp. 437-442)** — [FT]. Cite only as the origin of the feature style.
- *Summary.* The dataset has 30 subjects with a waist-mounted Samsung Galaxy S II and 6 activities. The signals are accelerometer and gyroscope at 50 Hz. Noise is removed with a 20 Hz Butterworth filter, and a 0.3 Hz Butterworth low-pass filter separates gravity from body acceleration. The windows are 2.56 s with 50% overlap. **561 time- and frequency-domain features** are computed per window, including `angle` between vectors.
- *Numbers:* a one-vs-all RBF-SVM reached **96%** on 2,947 test windows. Sitting has the lowest recall, **88%** (57 of 491 sitting windows predicted as standing).
- We do not use its data.
- URL: https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf

**Surveys and benchmarks on cross-domain / cross-device HAR**
- **Cai, Guo, Salim & Hong 2025, "Towards Generalizable Human Activity Recognition: A Survey" (arXiv:2508.12213)** — [ABS]. It reviews **229 papers and 25 public datasets** on generalisation of IMU-based HAR under user, placement and environment shift. It splits methods into model-centric (pre-training, end-to-end, LLM-based) and data-centric (multi-modal, augmentation). Open issues are data scarcity, efficient training and reliable evaluation. URL: https://arxiv.org/abs/2508.12213
- **Chakma, Faridee, Ghosh & Roy 2023, "Domain Adaptation for IMU-based HAR: A Survey" (arXiv:2304.06489)** — [FT] (ar5iv). It attributes heterogeneity to placement, user traits and manufacturer differences in sensor acquisition. Methods are grouped into divergence minimisation, adversarial/GAN, normalisation statistics and semi-supervised approaches. It gives no single aggregate cross-device drop. URL: https://arxiv.org/abs/2304.06489
- **Lu, Zhu & Wang 2025, HAROOD benchmark (arXiv:2512.10807)** — [FT] (v2 HTML). It covers 6 datasets and 16 DG algorithms, each with CNN and Transformer backbones and 2 model-selection protocols.
  - "No single method consistently outperforms others."
  - Oracle selection beats training-domain validation by "nearly 2 percentage points".
  - CORAL, Fish and Fishr are "safer choices".
  - The sections on the experiments define cross-person, cross-position, cross-dataset and cross-time. "Cross-device" appears in the abstract but has no separate results table. URL: https://arxiv.org/abs/2512.10807

**Extra sources used in 2c** (all [FT] unless noted):
- Cho & Yoon 2018 (hierarchy): https://doi.org/10.3390/s18041055
- Del Rosario et al. 2019 (orientation angle): https://doi.org/10.3390/s19132845
- Scheurer et al. 2020 (decompositions / expert hierarchies): https://doi.org/10.3390/s20041208
- Ravi 2020 (stacking on UCI-HAR): https://arxiv.org/abs/2009.10312
- Dietterich & Bakiri 1995 (ECOC) and Elkan 2001 (cost-sensitive thresholds): standard references, not re-read this session.

---

## BibTeX

```bibtex
@inproceedings{stisen2015smart,
  author    = {Stisen, Allan and Blunck, Henrik and Bhattacharya, Sourav and Prentow, Thor Siiger and Kj{\ae}rgaard, Mikkel Baun and Dey, Anind and Sonne, Tobias and Jensen, Mads M{\o}ller},
  title     = {Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition},
  booktitle = {Proceedings of the 13th ACM Conference on Embedded Networked Sensor Systems (SenSys)},
  pages     = {127--140},
  year      = {2015},
  doi       = {10.1145/2809695.2809718}
}

@article{bento2022comparing,
  author  = {Bento, Nuno and Rebelo, Joana and Barandas, Mar{\'i}lia and Carreiro, Andr{\'e} V. and Campagner, Andrea and Cabitza, Federico and Gamboa, Hugo},
  title   = {Comparing Handcrafted Features and Deep Neural Representations for Domain Generalization in Human Activity Recognition},
  journal = {Sensors},
  volume  = {22},
  number  = {19},
  pages   = {7324},
  year    = {2022},
  doi     = {10.3390/s22197324}
}

@inproceedings{gulrajani2021search,
  author    = {Gulrajani, Ishaan and Lopez-Paz, David},
  title     = {In Search of Lost Domain Generalization},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021},
  note      = {arXiv:2007.01434}
}

@inproceedings{gong2022note,
  author    = {Gong, Taesik and Jeong, Jongheon and Kim, Taewon and Kim, Yewon and Shin, Jinwoo and Lee, Sung-Ju},
  title     = {{NOTE}: Robust Continual Test-time Adaptation Against Temporal Correlation},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022},
  note      = {arXiv:2208.05117}
}

@article{wang2023oftta,
  author  = {Wang, Shuoyuan and Wang, Jindong and Xi, Huajun and Zhang, Bob and Zhang, Lei and Wei, Hongxin},
  title   = {Optimization-Free Test-Time Adaptation for Cross-Person Activity Recognition},
  journal = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume  = {7},
  number  = {4},
  pages   = {1--27},
  year    = {2023},
  doi     = {10.1145/3631450}
}

@inproceedings{um2017data,
  author    = {Um, Terry Taewoong and Pfister, Franz Michael Josef and Pichler, Daniel and Endo, Satoshi and Lang, Muriel and Hirche, Sandra and Fietzek, Urban and Kuli{\'c}, Dana},
  title     = {Data Augmentation of Wearable Sensor Data for {P}arkinson's Disease Monitoring using Convolutional Neural Networks},
  booktitle = {Proceedings of the 19th ACM International Conference on Multimodal Interaction (ICMI)},
  year      = {2017},
  note      = {arXiv:1706.00527}
}

@inproceedings{rosenfeld2021risks,
  author    = {Rosenfeld, Elan and Ravikumar, Pradeep and Risteski, Andrej},
  title     = {The Risks of Invariant Risk Minimization},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021},
  note      = {arXiv:2010.05761}
}

@inproceedings{anguita2013public,
  author    = {Anguita, Davide and Ghio, Alessandro and Oneto, Luca and Parra, Xavier and Reyes-Ortiz, Jorge L.},
  title     = {A Public Domain Dataset for Human Activity Recognition Using Smartphones},
  booktitle = {Proceedings of the 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)},
  pages     = {437--442},
  address   = {Bruges, Belgium},
  year      = {2013}
}

@article{cai2025generalizable,
  author  = {Cai, Yize and Guo, Baoshen and Salim, Flora and Hong, Zhiqing},
  title   = {Towards Generalizable Human Activity Recognition: A Survey},
  journal = {arXiv preprint arXiv:2508.12213},
  year    = {2025}
}

@article{chakma2023domain,
  author  = {Chakma, Avijoy and Faridee, Abu Zaher Md and Ghosh, Indrajeet and Roy, Nirmalya},
  title   = {Domain Adaptation for Inertial Measurement Unit-based Human Activity Recognition: A Survey},
  journal = {arXiv preprint arXiv:2304.06489},
  year    = {2023}
}

@article{lu2025harood,
  author  = {Lu, Wang and Zhu, Yao and Wang, Jindong},
  title   = {{HAROOD}: A Benchmark for Out-of-distribution Generalization in Sensor-based Human Activity Recognition},
  journal = {arXiv preprint arXiv:2512.10807},
  year    = {2025}
}

@article{cho2018divide,
  author  = {Cho, Heeryon and Yoon, Sang Min},
  title   = {Divide and Conquer-Based {1D} {CNN} Human Activity Recognition Using Test Data Sharpening},
  journal = {Sensors},
  volume  = {18},
  number  = {4},
  pages   = {1055},
  year    = {2018},
  doi     = {10.3390/s18041055}
}

@article{delrosario2019learning,
  author  = {Del Rosario, Michael B. and Lovell, Nigel H. and Redmond, Stephen J.},
  title   = {Learning the Orientation of a Loosely-Fixed Wearable {IMU} Relative to the Body Improves the Recognition Rate of Human Postures and Activities},
  journal = {Sensors},
  volume  = {19},
  number  = {13},
  pages   = {2845},
  year    = {2019},
  doi     = {10.3390/s19132845}
}

@article{scheurer2020using,
  author  = {Scheurer, Sebastian and Tedesco, Salvatore and Brown, Kenneth N. and O'Flynn, Brendan},
  title   = {Using Domain Knowledge for Interpretable and Competitive Multi-Class Human Activity Recognition},
  journal = {Sensors},
  volume  = {20},
  number  = {4},
  pages   = {1208},
  year    = {2020},
  doi     = {10.3390/s20041208}
}

@article{ravi2020stacked,
  author  = {Ravi, Ambareesh},
  title   = {Stacked Generalization for Human Activity Recognition},
  journal = {arXiv preprint arXiv:2009.10312},
  year    = {2020}
}

@article{dietterich1995ecoc,
  author  = {Dietterich, Thomas G. and Bakiri, Ghulum},
  title   = {Solving Multiclass Learning Problems via Error-Correcting Output Codes},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {2},
  pages   = {263--286},
  year    = {1995},
  doi     = {10.1613/jair.105}
}

@inproceedings{elkan2001foundations,
  author    = {Elkan, Charles},
  title     = {The Foundations of Cost-Sensitive Learning},
  booktitle = {Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)},
  pages     = {973--977},
  year      = {2001}
}
```

Notes on the BibTeX:
- The NeurIPS and ICLR venues for NOTE, DomainBed and Rosenfeld, the Um et al. ICMI proceedings number, and the Dietterich/Elkan details come from my own knowledge. The arXiv pages confirmed ICLR 2021 for Rosenfeld and ICMI 2017 for Um. Every other venue, volume and DOI was checked against Crossref or the paper itself in this session.
