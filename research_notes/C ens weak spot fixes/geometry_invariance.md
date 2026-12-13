# Geometry invariance for C_ens: making a precomputed-feature HAR model robust to signed axis permutations, sign flips and rotations, one test row at a time

Scope: C_ens (RBF-SVM + XGBoost soft vote on kept columns 0-64 and 266-560; 65-265 never used). Weak spot: signed axis
permutations of the test device. Accuracy is 26-40 % at F2 levels 1, 2 and 4, and single flips cost 10-20 points,
mostly on sit/stand (see `research/t4_robust/results/cens_weakspots.md`).

Local code facts checked for these notes (not from the literature):
- `research/t4_robust/feat.py::_geometry(X, p, s)` already implements the exact feature-space action of a signed
  permutation (p = permutation, s = signs) on offset-removed rows (X - base). The rules are:
  - std/mad/energy/iqr/entropy/arCoeff are permuted only.
  - mean is permuted and multiplied by s.
  - max/min are permuted, and a flipped axis maps to (-min, -max).
  - correlations are permuted and multiplied by s_i*s_j.
  - All per-axis spectral stats (fBodyAcc, fBodyAccJerk, fBodyGyro, including bandsEnergy, maxInds, meanFreq,
    skewness, kurtosis) are permuted only.
  - angle(X|Y|Z, gravityMean), cols 558-560, are permuted and multiplied by s.
  - angles 554-557 and all f*Mag columns 503-553 are unchanged.
- `corrupt.py::prim_geo` already gives a per-row training primitive, using GEO_KINDS = flip1, swap2, flip1+swap2,
  flip2, signed_perm.
- So the group (the 48 signed permutations, the hyperoctahedral group) acts on the kept vector exactly and cheaply.
  Every method below can be implemented per row without pooled test statistics.
- Kept columns sorted by how they behave under this group (0-indexed, from `features.txt`):
  - Fully invariant (about 59 columns):
    - tBodyAcc-sma (15) and tGravityAcc-sma (55)
    - angle(tBodyAccMean, gravity) and the three other body-vector/gravity angles (554-557)
    - all f*Mag blocks (503-553)
  - Sign-invariant but permuted (most of the kept set):
    - tBodyAcc and tGravityAcc std/mad/energy/iqr/entropy (3-8, 16-24, 43-48, 56-64) and arCoeff (25-36)
    - all fBodyAcc, fBodyAccJerk and fBodyGyro per-axis columns (266-502)
  - Signed and permuted (the most fragile):
    - means (0-2, 40-42), max/min (9-14, 49-54), correlations (37-39), angle(XYZ, gravityMean) (558-560)
    - The gravity direction, which separates lay from sit/stand on a waist phone, lives only in 40-42, 49-54 and
      558-560.

## Q1. Which invariant transforms of per-axis triplets exist, and what does the HAR literature report for orientation/placement invariance?

### Takeaway
Invariant or orientation-normalised representations reliably recover most of the accuracy lost to random orientation.
They never fully match a fixed-orientation model, and the loss concentrates on static postures, because the posture cue
is the direction of gravity in the device frame. Ranked by reported accuracy:
1. Gravity/earth-frame plus differential-rotation representations: about 4.7 points below reference.
2. SVD/PCA-of-segment transforms: about 7.6-8.4 points.
3. Gravity-aligned components: about 12 points.
4. The plain Euclidean norm: about 13.5-18.8 points.
5. Doing nothing under random rotation: about 21-32 points.

### Cited Findings
- **Yurtman & Barshan 2017 (Sensors 17(8):1838):**
  - Five datasets (A-E). Dataset C is a smartphone with accelerometer and gyroscope, six activities, and the most
    subjects. Four classifiers: Bayesian decision, k-NN k=7, RBF-SVM, ANN. 10-fold CV and leave-one-subject-out.
  - The heuristic orientation-invariant transform (OIT) maps each 3-D sample to 9 invariants: the norms of the vector
    and of its first and second differences, the angles between successive vectors and differences, and the angles
    between successive rotation axes.
  - The SVD-based OIT keeps Σ·Wᵀ of each segment's 3×N matrix. It is invariant up to axis signs. Accelerometer,
    gyroscope and magnetometer of one unit share one 3×3 transform.
  - Average accuracy drop versus fixed orientation:

    | condition | average drop |
    |---|---|
    | random rotation, no transform | 21.21 % |
    | Euclidean norm only | 13.50 % |
    | heuristic OIT (9 elements) | 15.54 % |
    | SVD-based OIT | 7.56 % |

  — [Yurtman & Barshan 2017, MDPI](https://www.mdpi.com/1424-8220/17/8/1838)
- Abstract of the same paper: the transforms "achieve nearly the same recognition accuracy as fixed orientation" and
  the degradation is "acceptable". — [DOAJ record](https://doaj.org/article/80946502acf440deac0ffcfa5c519f9d)
- **Yurtman, Barshan & Fidan 2018 (Sensors 18(8):2725), quaternion/earth-frame method.** Averages over 7 classifiers on
  a 19-activity, 5-unit dataset:

  | approach | drop vs reference | implied accuracy |
  |---|---|---|
  | fixed orientation (reference) | — | 87.2 % |
  | random rotation, standard system | 31.8 points | ≈55.4 % |
  | Euclidean norm | 18.8 points | |
  | earth-frame sequences | 12.5 points | |
  | components along/perpendicular to gravity | 12.2 points | |
  | SVD-based | 8.4 points | |
  | proposed: earth-frame data + differential quaternion between consecutive samples | 4.7 points | ≈82.5 % |

  — [Yurtman et al. 2018, MDPI](https://www.mdpi.com/1424-8220/18/8/2725)
- **Static postures in the same 2018 paper:**
  - Stationary activities A1-A4 drop from 81.2 % (fixed orientation) to 42.6 % under random rotation.
  - Existing invariant methods reach 31.7-62.2 %, and the Euclidean norm was "particularly poor".
  - The best method reaches 66.8 %.
  - Sitting was the most misclassified class, mostly as lying on the back. The authors attribute this to losing the
    gravity and magnetic-field orientation cues that distinguish postures.

  — [Yurtman et al. 2018](https://www.mdpi.com/1424-8220/18/8/2725)
- **Üstev (Boğaziçi thesis), smartphone, user/device/orientation/position-independent HAR.** Converting phone
  coordinates to earth coordinates raised user-independent accuracy to 98 % and orientation-independent accuracy to
  95 %. Raw acceleration gave >96 % in device/model-dependency tests. — [Üstev thesis](https://digitalarchive.library.bogazici.edu.tr/bitstreams/644fe58e-09f9-4c74-9049-0dbfc3c65e44/download)
- **Gil-Martín et al. 2023 (Sensors 23(13):5845), consistent reference system.**
  - The frame is estimated from the gravity and forward-movement directions. Tri-axial acceleration is mapped into it
    before feature extraction. Evaluated on six datasets with subject-wise CV.
  - On WISDM, orientation changes cut accuracy from 91.57 % to 89.19 %; the method restores 91.46 %.

  — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346883); [DOAJ](https://doaj.org/article/ac54ed24ea9d427fa1b431716672efee)
- Magnitude-only features are orientation-robust "but did not obtain the best performance". One reported comparison
  shows per-person reversals for standing: tri-axial 0 vs magnitude 0.92 for one participant, and 0.94 vs 0.55 for
  another. — search summaries of [PMC4634510](https://pmc.ncbi.nlm.nih.gov/articles/PMC4634510) and [arXiv 1903.12616](https://arxiv.org/pdf/1903.12616) (numbers seen in search snippets only, not verified in full text)
- **TRI-HAR (Baek et al., ISWC 2026, arXiv 2608.15621):** an SO(3)-equivariant backbone per IMU location plus an
  invariant projection. It reports stable macro-F1 under independent per-location SO(3) rotations on four multi-IMU
  benchmarks, and beats rotation-augmented baselines without rotation augmentation. No numbers in the abstract. — [arXiv abs](https://arxiv.org/abs/2608.15621)
- A Stanford CS230 project keeps only the earth-frame acceleration component along gravity to remove phone-orientation
  effects. — [CS230 report](https://cs230.stanford.edu/projects_spring_2021/reports/11.pdf)
- Patent US10564177 describes extracting gravity, removing it to get body acceleration, and rotating into a fixed
  reference direction for orientation-independent HAR. — [Google Patents](https://patents.google.com/patent/US10564177)

### Inferences
Transforms that fit C_ens's precomputed triplets per row (derived from the local operator above, not from papers):
- **Fully invariant set:** use the existing ~59 invariant columns (sma, 554-557, f*Mag) as-is.
- **Sorted triplets:** for permute-only triplets (std, energy, iqr, entropy, arCoeff, all f-axis stats and bands), sort
  the three axis values. This is invariant to all 48 elements. Symmetric polynomials (sum, sum of pairwise products,
  product) carry the same information, and sorted values are easier for trees.
- **|mean| triplets:** for signed means (0-2, 40-42), take absolute values and then sort. For max/min pairs use the
  sign-invariant pair (max(|max|, |min|), min(|max|, |min|)) per axis, then sort. For correlations (37-39), use |corr|
  sorted, or the sign-invariant product corr_xy·corr_xz·corr_yz.
- **Canonical axis order instead of independent sorting (better):** sorting each block independently destroys the
  cross-block link "the axis with the largest gravity is also the axis with the largest walking spectrum". A single
  shared canonical permutation applied to every block keeps that link. See Q3: this is a canonicalisation.
- **Gravity-aligned scalars from the kept columns:**
  - |g| from 40-42 (or from 558-560 via cos).
  - 554-557 (body-vector to gravity angles), already invariant.
  - Projections of per-axis spectral energies onto ĝ² weights, e.g. Σ_i ĝ_i²·E_i as a "vertical-ish energy" proxy.
    This is invariant to signed permutations, because ĝ_i² and E_i permute together. It approximates the
    "along/perpendicular to gravity" decomposition that Yurtman 2018 found about as good as the earth frame (12.2
    points).
- **Rank of fit to C_ens:** the SVD and earth-frame/quaternion methods need raw sequences, which C_ens no longer has.
  For a pure 561-feature pipeline, only the sorted/abs/gravity-weighted scalar constructions and group operations
  apply. The literature numbers are therefore an upper bound on what feature-level invariance achieves.
- **Expected posture loss:** losing gravity direction should cost mainly sit/stand/lay. In Yurtman 2018, static
  postures fell 81→67 % even with the best invariant method. For a waist phone (UCI-HAR), lay vs stand is mostly
  "which device axis carries gravity", so a fully invariant C_ens should lose much of lay vs sit/stand.

### Gaps
- No Henpraserttae paper was found in the searches (author name not matched), so no numbers are cited for it.
- Per-dataset numbers for Yurtman 2017 (e.g. the UCI-like smartphone dataset C) are only in a figure. The text gives
  averages only.
- No paper found that tests orientation invariance specifically on the precomputed 561-feature UCI-HAR vector.
- The TRI-HAR full text is a compressed PDF, so its numbers could not be extracted.

## Q2. ADD invariant features alongside the originals (with axis-permutation augmentation) vs REPLACE them

### Takeaway
The literature mainly tests replacing (invariant-only pipelines) and pays a 5-19 point clean-accuracy price. Augmenting
training with rotations or permutations is the other well-supported route: large gains on rotated or placement-shifted
test data, and usually neutral-to-positive on clean data. No source tests "add invariant features + augmentation"
head-to-head on UCI-HAR features. For C_ens, adding plus augmenting (a hybrid) is the logical middle ground.

### Cited Findings
- **Um et al. 2017 (ICMI), CNN on wearable data for Parkinson's motor-state classification:** rotation plus permutation
  augmentation raised accuracy from about 77.5 % to about 87 %. Rotation is motivated as simulating sensor-placement
  differences between subjects. — [arXiv 1706.00527](https://arxiv.org/pdf/1706.00527); [code](https://www.github.com/terryum/Data-Augmentation-For-Wearable-Sensor-Data)
- **Structured contrastive learning paper (arXiv 2511.14920), rotated test conditions:** plain random-rotation
  augmentation lifted accuracy from 58.64 % to 84.03 % and rotation consistency from 64.97 % to 94.57 %. Their own
  method reached 86.65 % / 95.38 %. — [arXiv 2511.14920](https://arxiv.org/pdf/2511.14920) (numbers from search summary)
- A 2025 pedestrian activity recognition study found "data augmentation through rotation and multi-head architectures"
  the most consistently effective robustness methods. — search summary, [arXiv 2502.17520](https://www.arxiv.org/pdf/2502.17520)
- TRI-HAR authors argue that augmentation-based robustness "hinges on which transformations get sampled". Built-in
  invariance beats rotation-augmented baselines on per-location rotations. — [arXiv 2608.15621](https://arxiv.org/abs/2608.15621)
- **Replacement costs (Q1 numbers):** Euclidean norm 13.5-18.8 points, SVD 7.6-8.4 points, best earth-frame method 4.7
  points below fixed orientation. — [Yurtman 2017](https://www.mdpi.com/1424-8220/17/8/1838); [Yurtman 2018](https://www.mdpi.com/1424-8220/18/8/2725)
- One placement study (2015) reports that motion-only (invariant) information gives around 70 % placement-recognition
  accuracy, and adding orientation and rotation information raises it to 85%. Discarding orientation information
  costs accuracy whenever orientation is informative. — search summary of [PMC4634510](https://pmc.ncbi.nlm.nih.gov/articles/PMC4634510)
- **Within this project:** MIX2, which includes a spectral-only LightGBM (sign-invariant but permutation-sensitive
  columns), reaches 53-58 % on the F2 swap levels versus C_ens 26-40 %, and 97 % vs 78 % on saturation. Partial
  invariance helps but is not enough. — local, [cens_weakspots.md](/home/elhussienawad/HAR/research/t4_robust/results/cens_weakspots.md)

### Inferences
- **REPLACE (invariant-only model):**
  - Gives guaranteed robustness to all 48 elements.
  - Clean cost by analogy is about 5-15 points overall, concentrated on sit/stand/lay.
  - Best used as a fallback ensemble member, not as the main model.
- **ADD + augment:**
  - Add the invariant block (sorted/abs triplets, gravity-weighted energies, |g|) to the 360 kept columns.
  - Train with `prim_geo` on a fraction of copies, e.g. 1-2 geo copies per original, like the existing mix0.5
    copies.
  - The model can then use axis identity when it looks plausible and invariants otherwise.
  - Risk: with augmentation, the model learns that "gravity on Z" can be any posture. This erodes the clean lay vs
    stand boundary, which is the same identifiability limit as REPLACE, just learnt softly.
  - Control the risk with the augmentation rate. Report clean accuracy and per-class recall for sit/stand/lay at each
    rate.
- **Evaluation hygiene (PREREG):** because `prim_geo` is the F2 corruption primitive, using it in training requires the
  leave-one-family-out (LOFO) protocol. Choose the augmentation rate with F2 held out, and then score F2 once.
  Invariant feature engineering itself uses no labels or test statistics, so it is leak-free per row.
- **Model note:** RBF-SVM and XGBoost do not exploit invariance structurally. Augmentation multiplies training size
  (48 elements possible); sampling a few random elements per row is the standard practice in Um 2017.

### Gaps
- No direct comparison found of "invariant features added + augmentation" against "invariant-only", for HAR with
  handcrafted features.
- No reported numbers for axis-permutation augmentation on UCI-HAR's 561-feature vector.

## Q3. Test-time augmentation over the 48 signed permutations, or canonicalisation (e.g. aligning by the gravity mean) — evidence and pitfalls

### Takeaway
Averaging predictions over the 48 group elements (group averaging / frame averaging) gives an exactly invariant
classifier. It is per row, and cheap here: 48 transformed copies of one row through `_geometry`. Canonicalisation (map
each row to a canonical element using the gravity vector) is also exact and 48× cheaper, but it is discontinuous near
ties and can be no better than averaging for generalisation. Both make the model invariant, so both inherit the posture
identifiability loss. Neither should be applied to a model trained only on unpermuted data without also training on the
orbit or canonical form.

### Cited Findings
- **Ma et al., NeurIPS 2024, "A Canonicalization Perspective on Invariant and Equivariant Learning":**
  canonicalisation gives a unified understanding of frame averaging (averaging over a small input-dependent subset of
  the group). It also designs better frames for eigenvector sign/basis ambiguity, which is the same sign problem as
  axis flips. — [arXiv 2405.18378](https://arxiv.org/abs/2405.18378); code PKU-ML/canonicalization
- Kaba et al. learn a canonicalisation function with a small network instead of heuristics, with expressivity
  comparable to frame averaging (Puny et al. 2022). — [arXiv 2211.06489](https://arxiv.org/html/2211.06489v3)
- A 2026 analysis argues canonised models' generalisation bounds are at best equal to group-averaged models' bounds,
  and at worst equal to non-invariant models' bounds. — [arXiv 2605.11008](https://arxiv.org/html/2605.11008)
- **Shanmugam et al., ICCV 2021, "Better Aggregation in Test-Time Augmentation":**
  - TTA can raise average accuracy while flipping many correct predictions to wrong ones.
  - Whether it helps depends on training data, architecture and policy.
  - Learned aggregation weights beat simple averaging across 4 datasets and 6 models.

  — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html); [arXiv 2011.11156](https://arxiv.org/abs/2011.11156)
- **Gravity-based canonical frames in HAR:**
  - Üstev's earth-frame conversion: 95 % orientation-independent accuracy.
  - Gil-Martín 2023: gravity + forward-direction frame, WISDM restored 89.19→91.46 %.
  - Yurtman 2018: along/perpendicular to gravity costs 12.2 points, earth frame 12.5 points.

  — [Üstev](https://digitalarchive.library.bogazici.edu.tr/bitstreams/644fe58e-09f9-4c74-9049-0dbfc3c65e44/download); [Gil-Martín](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346883); [Yurtman 2018](https://www.mdpi.com/1424-8220/18/8/2725)
- Test-time augmentation for IMU HAR specifically: the searches found no paper. — (absence of evidence; see Gaps)

### Inferences
Concrete per-row designs, ranked for C_ens:
1. **Orbit-trained model + 48-element TTA (group averaging).**
   - Train on randomly signed-permuted copies; this needs LOFO with F2 held out.
   - At test time, compute the softmax for all 48 `_geometry(row, p, s)` copies and average.
   - Exact invariance, no tie discontinuity. Cost is 48× inference per row, which is trivial for SVM/XGB on 360
     columns.
   - TTA on the current model, trained on unpermuted data only, would average over 47 out-of-distribution copies plus
     1 correct one. Expect it to hurt clean accuracy. Shanmugam: TTA flips correct predictions when the policy does not
     match training.
2. **Gravity canonicalisation (frame = 1 element).**
   - Take g = cols 40-42 (offset-removed, i.e. X - base). The alternative is angles 558-560, which `_geometry` treats
     as ∝ g with sign.
   - Choose p, s so that |g| components are in a fixed order (e.g. the axis with the largest |g| goes to the training
     device's dominant gravity axis) and signs are positive. Apply `_geometry(row, p, s)`, then train and test the model
     on canonicalised rows.
   - Pitfall 1: near ties in |g_i| (device at about 45° between axes), the chosen element jumps, so nearby rows get
     very different canonical forms. Fix with a frame of the 2-4 nearly tied elements, averaged with weights.
     Ma et al.'s frame view supports averaging over a small input-dependent frame.
   - Pitfall 2, the posture killer: in UCI-HAR (waist phone), stand/sit have gravity mainly on one device axis and lay
     on another. Canonicalising "largest-|g| axis → fixed slot" maps lay onto the same gravity layout as stand. Lay vs
     stand then rests on weak residual cues (tilt angles 554-557, motion spectra). This matches the Yurtman 2018 static
     drop to 66.8 %.
   - Pitfall 3: the gravity estimate is itself corruptible (F1 calibration, F5 saturation). A wrong canonical element
     corrupts every block at once.
3. **Likelihood-selected element (a "most plausible orientation" test-time search).**
   - For each of the 48 copies, score in-distribution plausibility against the training set (e.g. KNN distance to the
     4,000 training rows already used by E3, or the classifier's max-probability). Pick the best element or
     softmax-weight the copies.
   - This keeps axis identity when the corruption is a nuisance and the clean orientation is recognisable. Because the
     search runs per row, a static permuted "stand" can look exactly like a clean "lay", so it is ambiguous for exactly
     the hard classes.
   - Tie the gravity choice to the gravity-independent content where possible: walking-style rows have
     axis-specific spectra (fBodyAcc per axis) that identify the vertical axis even when gravity is ambiguous.
   - This method has no direct literature support; it is untested.
4. **Fundamental limit (reasoning, not from a source).** If the test device's signed permutation is arbitrary and
   unknown per row, then any per-row invariant method cannot separate two static postures whose windows differ only by
   which device axis carries gravity. Some loss on lay vs sit/stand under geometry corruption is unavoidable. Only
   per-device (pooled) estimation or a forward-direction frame from walking (Gil-Martín) breaks the tie. Pooled
   estimation is excluded by the constraints.

### Gaps
- No HAR paper found that reports TTA over axis permutations; numbers would have to come from our own LOFO runs.
- The impossibility of continuous canonicalisation for finite or sign groups is known in the equivariance literature
  (e.g. Dym et al. 2024). I did not retrieve a source in this session, so the claim is unverified here.

## Q4. Which kept UCI-HAR features are already sign- or permutation-invariant, and do models restricted to them lose little clean accuracy?

### Takeaway
About 59 kept columns are fully invariant to signed permutations (sma 15 and 55, angles 554-557, f*Mag 503-553). About
280 more are sign-invariant but permuted (all per-axis spectra 266-502, and time std/mad/energy/iqr/entropy/arCoeff).
Only about 25 signed columns carry the gravity direction. Literature suggests magnitude-only models lose 13-19 points
on average and much more on static postures. The project's own spectral-only LightGBM (part of MIX2) shows
spectral-heavy models are robust to saturation but still permutation-sensitive.

### Cited Findings
- **Column classes:** see the header bullets. They are derived from `features.txt` (UCI-HAR, 0-indexed) and the
  project's `_geometry` operator (`/home/elhussienawad/HAR/research/t4_robust/feat.py`, lines 52-86).
  - Magnitude spectra are "sign-invariant, permute only".
  - angle(XYZ, gravityMean) changes sign and permutes.
  - angles 554-557 are invariant.

  — local code, no external source
- Euclidean-norm-only representations: average drop 13.50 % (Yurtman 2017, five datasets) and 18.8 points (Yurtman
  2018). They were particularly poor for stationary activities. — [Yurtman 2017](https://www.mdpi.com/1424-8220/17/8/1838); [Yurtman 2018](https://www.mdpi.com/1424-8220/18/8/2725)
- Magnitude features "showed good robustness, but they did not obtain the best performance". Another study reports
  "similar accuracy values can be obtained by simply using the magnitude". The evidence conflicts by dataset and
  activity set. — search summaries of [PMC10346883](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346883) and [PMC4634510](https://pmc.ncbi.nlm.nih.gov/articles/PMC4634510)
- Rotation sensitivity varies by dataset: one review reports some datasets losing about 30 % to rotation and others
  losing nothing, and 2-11 % drops from rotation depending on the training dataset. — search summary of [PMC11769501](https://pmc.ncbi.nlm.nih.gov/articles/PMC11769501) (attribution to Yurtman/Barshan not verified)
- **Project evidence:**
  - MIX2 with a spectral-only LightGBM (cols 266-560) survives saturation (97→80 % vs C_ens 78→63 %).
  - It gets 53-58 % vs 26-40 % on F2 swaps. Spectra are sign-invariant, but the per-axis spectra are still permuted by
    swaps, hence still well below clean.

  — [cens_weakspots.md](/home/elhussienawad/HAR/research/t4_robust/results/cens_weakspots.md)

### Inferences
- **Clean cost of a fully invariant model (59 columns, or 59 + sorted triplets):** dynamic classes (walk, up, down)
  should survive well, because f*Mag and sorted spectral triplets carry gait energy and frequency. Static classes will
  suffer, since only |g| (about constant), angles 554-557 and tiny motion spectra remain. A clean drop of roughly
  5-15 points is expected, mostly in lay/sit/stand. This is extrapolated from Yurtman's numbers and must be measured.
- **Cheapest experiment:** fit the existing SVM/XGB on (a) the 59 invariant columns only, and (b) 59 + sorted/abs
  triplets of every kept block. Report clean LODO accuracy and F2 levels 0-4 per class. Expected result: F2 becomes
  identical to clean by construction for (a) and (b).
- **Recommended ranking for C_ens (per row, leak-free, LODO + LOFO compatible):**
  1. Add an invariant-block member to the ensemble (59 invariant columns + sorted/abs triplets + gravity-weighted
     energies), trained on clean data.
     - Gate or weight it against C_ens by a per-row "geometry plausibility" score. One option: KNN distance of the raw
       row to training versus the distance of its best-scoring signed permutation; the 48 copies are cheap.
     - When the row looks permuted, trust the invariant member; otherwise trust C_ens. This keeps clean sit/stand.
  2. Orbit augmentation (`prim_geo`, with F2 held out under LOFO) plus 48-element TTA on the main model: exact
     invariance, at the cost of lay vs sit/stand. Report the clean per-class price.
  3. Gravity canonicalisation with a small tie-frame: cheaper than 2 but more fragile (ties, gravity-column
     corruption).
  4. Likelihood-selected orientation (best of 48 by KNN plausibility) applied to the existing C_ens without
     retraining. This is the only option that can keep clean accuracy exactly (identity is chosen when plausible). It is
     ambiguous for static postures and has no literature evidence.
- Whatever is chosen, compare it against the irreducible limit (Q3, point 4) rather than against clean accuracy.

### Gaps
- No published accuracy for a UCI-HAR model restricted to the Mag/angle columns was found. It must be measured locally.
- I found no independent evidence on whether `_geometry`'s treatment of max/min and normalised energy/entropy under
  flips exactly matches what a physically flipped sensor would produce after UCI's [-1, 1] column normalisation. The
  operator works on offset-removed values. If the real normalisation is not symmetric, the TTA/augmentation group may
  not match real devices exactly.
