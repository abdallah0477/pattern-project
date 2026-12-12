const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, ImageRun, LevelFormat, PageNumber, Footer, Header,
  TableOfContents, PageBreak,
} = require("docx");

const HAR = "/home/elhussienawad/HAR";
const REP = "/tmp/claude-1000/s/678515227288/scratchpad/rep";
const OUT = process.argv[2];

const FONT = "Calibri";
const W = 9026; // A4 width minus 2 x 1in margins, DXA

// ---------- inline markup: **bold**, *italic*, `code` ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, lvl = 0) => new Paragraph({ numbering: { reference: "bul", level: lvl }, children: runs(t), spacing: { after: 60, line: 264 } });
const N = (t, ref = "num") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 60, line: 264 } });
const TODO = (t) => new Paragraph({ children: [new TextRun({ text: `[TO FILL: ${t}]`, color: "C00000", bold: true, highlight: "yellow" })], spacing: { after: 120 } });

let figNo = 0, tabNo = 0;
function figure(file, widthIn, caption) {
  figNo++;
  const buf = fs.readFileSync(file);
  // PNG size from IHDR
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = Math.round(widthIn * 96), hpx = Math.round(wpx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx },
        altText: { title: `Figure ${figNo}`, description: caption, name: `fig${figNo}` } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, size: 19 }), ...runs(caption, { size: 19 })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(caption, header, rows, widths, opts = {}) {
  tabNo++;
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (cells, isHead, bold) => new TableRow({
    tableHeader: isHead,
    children: cells.map((c, i) => new TableCell({
      borders, width: { size: widths[i], type: WidthType.DXA },
      shading: isHead ? { fill: "DCE9F9", type: ShadingType.CLEAR, color: "auto" } : (bold ? { fill: "FFF4EE", type: ShadingType.CLEAR, color: "auto" } : undefined),
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: runs(String(c), { size: 18, bold: isHead || bold ? true : undefined }) })],
    })),
  });
  const hl = opts.highlight || [];
  return [
    new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 },
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, size: 19 }), ...runs(caption, { size: 19 })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [mk(header, true), ...rows.map((r, i) => mk(r, false, hl.includes(i)))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ============================ CONTENT ============================
const C = [];

// ---- title block ----
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 80 }, children: [new TextRun({ text: "Cairo University · Faculty of Engineering · Computer Engineering Department", size: 20, color: "595959" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "Pattern Recognition and Neural Networks, Fall 2026", size: 20, color: "595959" })] }));
C.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun("Robust Human Activity Recognition Across Unseen Devices")] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 }, children: [new TextRun({ text: "Final project report — Team 13", size: 28, color: "404040" })] }));
C.push(...table("Team members.", ["Member", "Role", "Student ID"], [
  ["[Name 1]", "T1 — Research and problem understanding", "[ID]"],
  ["[Name 2]", "T2 — Data analysis and preprocessing", "[ID]"],
  ["[Name 3]", "T3 — Modelling, validation and tuning", "[ID]"],
  ["[Name 4]", "T4 — Robustness, inference and deployment", "[ID]"],
], [3000, 4226, 1800]));
C.push(P("**Live demo (bonus):** [Streamlit Community Cloud link — add after deployment]", { alignment: AlignmentType.CENTER }));
C.push(P("**Code:** `code_13.zip` (infer.py, models/model_robust.pkl, Dockerfile, readme.md, requirements.txt)", { alignment: AlignmentType.CENTER }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// ---- TOC ----
C.push(new Paragraph({ children: [new TextRun({ text: "Contents", bold: true, size: 32, font: FONT })], spacing: { after: 120 } }));
C.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
C.push(P("*(In Word: right-click the table of contents → Update Field to fill in page numbers.)*", { alignment: AlignmentType.LEFT }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// ---- Abstract ----
C.push(H1("Abstract"));
C.push(P("Human activity recognition (HAR) models trained on smartphone inertial features often fail when the phone changes. We study a six-class HAR task with 561 precomputed features recorded on two devices (A and B), ranked on a third device we never see. A standard pipeline (StandardScaler and logistic regression) reaches 93.6% in within-device cross-validation but only 16.6% (A→B) and 17.3% (B→A) across devices, close to chance. A data-driven diagnosis shows that the devices differ by one constant additive offset of about −12.5 on a contiguous block of 121 features (15–135) with gain ≈ 1, and it uncovers a second, injected artifact that a device classifier cannot see: on features 65–265 both devices carry added noise whose size grows with the class label, so the noise level alone predicts the activity at 98%. We drop that label shortcut and replace the hard-coded offset with per-row window standardization, which is exactly invariant to any offset and positive gain shared by a window and needs only the test row itself."));
C.push(P("On top of this preprocessing we compared logistic regression, RBF-SVM, gradient-boosted trees (HGB, XGBoost) and about 300 ensembles under a nested, device-grouped cross-validation with pre-registered decision rules and synthetic unseen-device stress tests. A final robustness study then tested six defences against corruption types the model never saw in training (calibration errors, axis changes, noise, missing values, spikes, and a sealed family). The submitted model is an equal-weight RBF-SVM + XGBoost ensemble with physical-calibration augmentation and outlier-flag → KNN imputation. It reaches **98.16%** cross-device accuracy on clean data and **81.2%** mean accuracy on unseen corruption families (+4.5 points over the same ensemble without the two defences), at about **2–3 ms per sample** on one CPU thread."));

// ---- 1 Introduction ----
C.push(H1("1. Introduction"));
C.push(P("Smartphone-based HAR maps short windows of accelerometer and gyroscope signals to activities such as walking, climbing stairs, sitting, standing and lying down. A widely used representation computes 561 time- and frequency-domain statistics per 2.56 s window [1]; our data follows the same feature layout. Within one device these features are easy to classify: the original UCI-HAR study reported 96% test accuracy with an RBF-SVM [1]."));
C.push(P("The hard part is the device. Phones differ in sensor bias, sensitivity and sampling behaviour, and this heterogeneity is a documented cause of HAR degradation [2]. In this project the model is trained on two devices and is ranked on data from a device it has never seen, with accuracy as the dominant criterion and per-sample running time as the secondary one. Each test sample arrives as its own CSV file and is classified on its own: we never pool statistics across test files."));
C.push(P("Our contributions are:"));
C.push(B("**A data-driven diagnosis of the device shift and of a hidden label shortcut.** Per-feature mean differences, an adversarial device classifier with a permutation null and class-matched quantile fits show that the A/B difference is a pure additive offset on features 15–135. A separate per-row check finds a class-dependent noise block (65–265), shared by both devices, which device-shift diagnostics are blind to; we exclude it."));
C.push(B("**A per-row preprocessing pipeline that needs no test statistics.** Each row is standardized inside 19 windows of related features with its own median and standard deviation, which cancels any window-wide offset and positive gain exactly (Appendix A), and corrupted cells are detected and imputed from training rows."));
C.push(B("**An honest validation protocol.** Leave-one-device-out outer folds, inner folds grouped by original row so augmented copies never cross a split, pre-registered ADOPT rules, stress tests built with seeds and ranges disjoint from training, and a leave-one-corruption-family-out test that scores every defence on corruption it was not trained on."));
C.push(B("**A fast deployable system:** `infer.py`, a Docker image, an HTTP API and a public web demo, with 2–3 ms inference per clean sample."));

// ---- 2 Related work ----
C.push(H1("2. Related Work"));
C.push(P("**Domain generalization (DG).** DG trains on several source domains and is evaluated on an unseen one. DomainBed re-implemented nine DG algorithms on seven datasets and found that none improves on plain empirical risk minimization (ERM) by more than one point on average [3]. Feature-alignment methods such as DANN [4] and CORAL [5] align domains in a learned space, and Invariant Risk Minimization needs more training environments than spurious feature dimensions in the linear case [6] — we have two environments and at least 121 shifted features. In sensor HAR, the HAROOD benchmark reports that no single DG method consistently wins [7]; surveys list user, placement, environment and device as the main shift sources [8], [9]."));
C.push(P("**Test-time adaptation (TTA).** AdaBN [10] and TENT [11] adapt normalization statistics on target batches. On temporally correlated HAR streams naive test-batch statistics can be worse than no adaptation, while NOTE uses instance-aware normalization that works on a single sample [12]. Because our test rows are processed one at a time, we avoid any method that needs target batch statistics."));
C.push(P("**Sensor heterogeneity.** Stisen et al. recorded 36 devices of 13 models and showed that sensor heterogeneity impairs HAR [2]. Across 116 phones the 95th percentile of absolute accelerometer bias was 44–71 mg per axis [13], and per-device gain and offset are distinct enough to fingerprint phones [14]."));
C.push(P("**Per-sample normalization.** Layer Normalization is invariant to re-scaling of a single case and to a shift shared by all its units [15]; Instance and Group Normalization apply the same operator per channel or group [16], [17]. Time-series mining z-normalizes every subsequence for the same reason [18], and the Standard Normal Variate transform in spectroscopy standardizes each spectrum with its own mean and standard deviation [19] — the closest tabular, row-wise precedent of our preprocessing."));
C.push(P("**Classifiers, sit/stand and augmentation.** On UCI-HAR features linear and kernel models are strong, and sitting vs standing is the classic weak pair (sitting recall 88% in [1]). Handcrafted features with simple classifiers degrade less than deep representations under shift [20], which motivates our choice of classical models on 7,209 rows. Stacked ensembles did not beat a single linear SVM on UCI-HAR [21]. Um et al. showed that augmentation helps wearable-sensor models but warned that scaling can change labels when classes differ by intensity [22], which is why we keep gain augmentation moderate. Adversarial validation [23] trains a classifier to separate domains; we use it to locate the shift and to verify its removal."));

// ---- 3 Data analysis ----
C.push(H1("3. Problem and Data Analysis"));
C.push(H2("3.1 Data"));
C.push(P("Device A has 3,604 and device B 3,605 labelled windows, each with 561 numeric features and one of six roughly balanced classes (walking, upstairs, downstairs, sitting, standing, laying). There are no missing values and no constant columns. The column order matches the UCI-HAR feature list: for example column 0 behaves like `tBodyAcc-mean()-X` and columns 554–560 like the `angle(·, gravityMean)` features. Heavy tails are common: about half of the rows have at least one feature with a robust z-score above 10."));
C.push(P("Random k-fold validation is misleading here: the same baseline scores 93.6% within device and 16.6% across devices. All decisions in this project are therefore made on cross-device splits (train on A, test on B, and the reverse)."));
C.push(H2("3.2 The device shift is one additive offset on features 15–135"));
C.push(P("The standardized mean difference (SMD) between devices is above 1 only on the contiguous run of features 15–135 (Figure 1); the median |SMD| is 4.07 inside the block and 0.017 outside it. Inside the block the column offsets have mean −12.497 and standard deviation 0.053, and the per-class offsets lie between −12.486 and −12.515, so one constant per row explains the block. Class-matched quantile fits give a gain of 0.997 (IQR 0.981–1.007), indistinguishable from a split of device A against itself: the shift is a pure offset. Its size, 4–35 feature standard deviations, is far larger than a physical accelerometer bias, so we treat it as an injected perturbation and expect the hidden device to carry a shift of possibly different type and location."));
C.push(...figure(`${HAR}/research/figures/t1_smd_per_feature.png`, 6.2, "Per-feature standardized mean difference between devices A and B, before (blue) and after (orange) per-row centering of features 15–135 (shaded). The shift is confined to the block and disappears after centering."));
C.push(P("A device classifier (logistic regression and gradient boosting) separates the raw devices perfectly (ROC-AUC 1.000). After per-row centering of the block its AUC drops to 0.490–0.492, inside the label-permutation null (maximum 0.516 over 20 permutations), and no single feature separates the devices any more (highest univariate AUC 0.520). Figure 2 shows the same effect in PCA and t-SNE projections."));
C.push(...figure(`${HAR}/research/figures/t1_pca_tsne_device.png`, 3.9, "PCA and t-SNE coloured by device, before and after per-row centering of features 15–135. Raw data forms two device clusters; after centering the devices overlap."));
C.push(H2("3.3 A hidden label shortcut on features 65–265"));
C.push(P("A device classifier only finds features that *differ* between devices. Relating simple per-row statistics to the label revealed a second artifact that both devices share: features 65–265 carry zero-mean Gaussian noise whose standard deviation grows linearly with the class id (0.15, 1.10, 2.06, 3.01, 4.01, 4.99 for classes 0–5 on device A; the same on B; Figure 3). The boundaries are exact (the class-5 minus class-0 variance excess jumps from 0.02 at column 64 to 24.0 at column 65 and falls from 22.2 at column 265 to −0.03 at 266), and the signal-to-noise ratio inside the block is about 0.009."));
C.push(P("This single number predicts the activity at **98.0%** across devices. It has no physical meaning, so a new device need not reproduce it. A model that keeps these columns looks better than it is: an RBF-SVM reaches 98.8%/99.0% with them but collapses to 56% once the noise is equalized across classes. **We drop columns 65–265 in every model**, leaving 360 features. Rejected alternatives were dividing each row by its own noise level (still leaks) and rebuilding the columns by ridge regression from clean columns (+0.1 to +0.6 points, not worth the complexity)."));
C.push(...figure(`${HAR}/eda/figures/03b_noise_vs_class.png`, 6.2, "Left: noise standard deviation in features 136–265 by class (device A). Right: per-row standard deviation over the same features; the classes separate almost perfectly, which makes this block a label shortcut."));

// ---- 4 System overview ----
C.push(H1("4. System Overview"));
C.push(P("The project was organised in four phases, each with its own study, decision memo and pre-registered decision rule: **T1** problem analysis (Section 3), **T2** preprocessing and feature selection, **T3** model selection and ensembles, and **T4** robustness to unseen corruption plus deployment. Every phase was validated across devices, never with random splits, and every fitted object (scaler, thresholds, imputation bank, models, ensemble weights) was fitted on training rows only."));
C.push(...figure(`${REP}/fig_pipeline.png`, 6.4, "Inference pipeline of the submitted model (`models/model_robust.pkl`). Steps 1–5 are the preprocessing, steps 6–7 the ensemble. The per-sample timer covers everything after the CSV file is read."));
C.push(H2("4.1 Pipeline"));
C.push(N("**Sanitise and drop.** Non-finite or absurd values (|x| ≥ 10³) become missing; columns 65–265 are dropped (360 features remain).", "num1"));
C.push(N("**Flag outliers.** Within each window, a cell whose robust score (x − window median)/(1.4826·MAD) falls outside the training range [q0.0005, q0.9995] widened by 25% of its width is set to missing. Clean rows are untouched.", "num1"));
C.push(N("**Per-row window standardization.** The 360 kept columns are split into 19 contiguous windows of 20 features that never cross the 15–64 offset-block boundary. Each window is centred on the row's median and divided by the row's standard deviation (with a floor of 0.1 × the median training row std). Missing cells are ignored in the window statistics. A StandardScaler fitted on training data follows.", "num1"));
C.push(N("**KNN imputation and clipping.** Missing cells are replaced by the mean of the 10 most similar rows in a bank of 4,000 training rows, with distance measured on the row's observed cells only. Values are then clipped to ±10.", "num1"));
C.push(N("**Ensemble.** An RBF-SVM (C = 2³, γ = 2⁻⁸, inputs clipped to ±2; probabilities = softmax of its one-vs-rest decision values) and XGBoost (depth 4, learning rate 0.2, 500 rounds) are averaged with equal weights, and the arg-max is the predicted label. A row with no usable values at all falls back to class 5.", "num1"));
C.push(H2("4.2 Models and algorithms evaluated"));
C.push(...table("Model families evaluated, all on the same per-row preprocessing.", ["Family", "Variants", "Outcome"], [
  ["Logistic regression", "C grid, clipping, folded affine fast path", "Fast baseline (96.6% clean), worst robustness (p5 79%)"],
  ["RBF-SVM", "C 2⁰–2⁵, γ 2⁻¹⁰–2⁻⁶, input clip, noise level, bagging, Laplacian kernel", "Best single model; most robust to noise (p5 86.8%)"],
  ["HistGradientBoosting", "depth, leaves, trees, learning rate", "Same clean accuracy as SVM, lower p5, 5 ms/row"],
  ["XGBoost", "depth 2–8, 100–1,000 trees, column sampling, regularisation, dart, gblinear", "Same clean accuracy as SVM, 10× faster than HGB"],
  ["Ensembles", "soft vote, Platt-calibrated vote, stacking (LR), rank averaging, margin gating", "Small consistent gains; SVM + XGB kept"],
  ["Rejected by design", "IRM, DANN, CORAL, TENT, deep models", "Two training domains, 7.2k rows, single-row inference (Section 2)"],
], [2100, 3900, 3026]));
C.push(H2("4.3 Key architectural decisions"));
C.push(B("**No hard-coded device offset.** Per-row window standardization removes the A/B offset and any other offset or positive gain shared by a window, wherever it occurs on the hidden device."));
C.push(B("**No pooled test statistics.** Every step is a fixed function of the row and of constants fitted on training data, so predictions do not depend on which other files are in the test folder."));
C.push(B("**Robustness through augmentation, not through the test set.** Unknown shifts on the hidden device are simulated during training (random group gains/offsets/noise, physical calibration errors) and measured with stress tests the model never trained on."));
C.push(B("**Classical models.** With 7,209 rows of handcrafted features, an RBF-SVM and gradient-boosted trees match or beat everything else at a few milliseconds per row, which matters for the speed part of the ranking."));

// ---- 5 Experimental setup ----
C.push(H1("5. Experimental Setup"));
C.push(H2("5.1 Cross-validation strategy"));
C.push(B("**Outer loop: leave one device out.** Train on A, test on B, and the reverse. The test device is used only for reported numbers."));
C.push(B("**Inner loop: stratified 5-fold over the original rows of the training device.** Augmented copies are generated inside each inner-training fold, so copies of one row never appear on both sides. All hyperparameters, Platt calibrators, ensemble weights and stacking meta-learners were fitted on these inner out-of-fold scores only."));
C.push(B("**Why grouping matters:** a 5-fold split over augmented rows (copies on both sides) gives 98.95% for the SVM vs 97.86% with the grouped split; the grouped inner score matches the true cross-device accuracy (97.9%)."));
C.push(B("**Leakage checks.** Structural asserts on 100 inner splits (no original row or row content on both sides, no test-device row in training), and a shuffled-label run that stays at chance (15.2–17.4% outer, 16.0–18.3% inner)."));
C.push(H2("5.2 Stress tests and corruption families"));
C.push(P("One held-out device cannot show how a model reacts to a *different* shift, so every candidate was also scored on synthetic unseen devices built from the held-out real device, with seeds and ranges disjoint from the training augmentation:"));
C.push(B("**T2/T3 stress suite (src/stress.py)**: 13 scenarios — gain and offset on random or fixed feature blocks, combined shifts, Gaussian noise, spikes, missing cells — plus three held-out noise types (H1–H3) never used for training or selection. We report the mean and the 5th percentile (p5, the worst 5% of seeds)."));
C.push(B("**T4 corruption families (research/t4_robust/corrupt.py)**, five severities each: F1 physical calibration (per-column offsets, per-sensor gain applied the way gain affects each feature type, accelerometer axis bias); F2 geometry (signed axis permutations); F3 noise (Gaussian, Laplace, t₃); F4 missing values (random cells, whole feature groups); F5 impulse (spikes, stuck columns, saturation); and **F6, sealed**: a sampling-rate surrogate, drift and column permutation, scored once at the very end and never used for any choice."));
C.push(B("**Leave one family out (LOFO).** If a candidate's training recipe contains augmentation for family f, family f is scored by a model retrained without it. Every reported 'unseen' number therefore comes from a model that never saw that kind of corruption."));
C.push(H2("5.3 Pre-registered decision rules"));
C.push(P("Each study wrote its decision rule before running candidates. In T2/T3 a candidate was **ADOPTED** over the reference only if (a) clean accuracy stayed within 0.3 points or the McNemar test showed no significant difference (p ≥ 0.05), (b) the stress mean did not fall and (c) the stress p5 rose by at least 1 point (plus, in T3, held-out noise ≥ reference − 0.3). In T4 (file `PREREG.md`, hashed into every log) the rule was: (a) clean as above, (b) LOFO mean ≥ reference + 1.0, (c) no family worse by more than 1.0, (d) sitting and standing recall each ≥ reference − 1.0, (e) single-row latency ≤ 10 ms; at confirmation also (f) sealed F6 ≥ reference − 0.3."));
C.push(H2("5.4 Hyperparameters"));
C.push(...table("Final hyperparameters and how each was chosen.", ["Component", "Value", "Chosen by"], [
  ["Dropped columns", "65–265 (201 columns)", "T1/T2 shortcut analysis; identical on A, B and 100 bootstraps"],
  ["Window width / spread", "20 columns, std with floor 0.1 × median row std", "T2 ablation (widths 10–40; std vs MAD vs IQR)"],
  ["Scaler, clip", "StandardScaler, ±10", "T2"],
  ["Training augmentation", "3 copies: group gain 0.67–1.5 and offset ±2 sd on 1–3 groups + noise 0.05/0.05/0.5 sd; + 1 physical-calibration copy", "T2 noise grid, T3 SVM study, T4 E2"],
  ["Flag margin, KNN", "25% of the training band; k = 10; bank 4,000 rows", "Fixed in the T4 pre-registration (not tuned)"],
  ["RBF-SVM", "C = 2³, γ = 2⁻⁸, input clip ±2", "T3 inner-CV grid on objective J"],
  ["XGBoost", "depth 4, lr 0.2, 500 rounds", "T3 inner-CV sweep (X1–X5)"],
  ["Ensemble weights", "0.5 / 0.5 (no tuning)", "T4 pre-registration"],
], [2300, 3700, 3026]));
C.push(H2("5.5 Evaluation metrics"));
C.push(B("Cross-device accuracy on clean data (both directions, averaged), with exact McNemar tests between candidates on the same rows."));
C.push(B("Stress mean and p5; T4 per-family unseen accuracy U_f, their mean (LOFO mean) and the sealed-family accuracy."));
C.push(B("Per-class precision and recall and confusion matrices, with special attention to sitting vs standing."));
C.push(B("Single-row latency: median over 500–1,000 rows on one CPU thread, timed exactly as in `infer.py` (from after the CSV is read to after the prediction)."));

// ---- 6 Results ----
C.push(H1("6. Results"));
C.push(H2("6.1 Effect of the preprocessing"));
C.push(...table("Cross-device accuracy (%) of StandardScaler + logistic regression under different per-row transforms. † keeps the noise block and is inflated by the shortcut.", ["Per-row transform", "Cols 65–265", "A→B", "B→A"], [
  ["none", "kept", "16.6", "17.3"],
  ["centering of 15–135", "kept", "94.3", "93.6"],
  ["standardization of 15–135 †", "kept", "97.5", "97.5"],
  ["centering of 15–64", "dropped", "96.9", "96.5"],
  ["window standardization (final T2 pipeline), LR", "dropped", "97.3", "96.8"],
  ["window standardization, HGB", "dropped", "97.8", "98.1"],
], [4426, 1600, 1500, 1500], { highlight: [4, 5] }));
C.push(P("The T2 ablations, all evaluated across devices with the stress suite, settled the remaining preprocessing choices:"));
C.push(B("**Window width 20** gives the best robustness; clean accuracy is statistically equal for widths 10–40, but width 40 collapses to an 18.8% worst case."));
C.push(B("**Standard deviation as the spread** beats MAD (p < 0.001) and IQR (p = 0.009) on clean accuracy; robust spreads help only against spikes."));
C.push(B("**No training-outlier removal**: Isolation Forest at 1% or 5% never helps; unusual rows are exactly the device variety the model needs."));
C.push(B("**No feature selection or projection.** ANOVA-F, mutual information, L1-logistic and mRMR inside each fold (k = 30–200) never beat all 360 features; ANOVA-F and MI were often worse than random subsets because they pick near-duplicates. PCA alone is worse (92.2–95.6%), and PCA or LDA appended is neutral or worse. A shuffled-label control stays at chance (18–20%)."));
C.push(B("**Noise augmentation 0.05 sd** is the only level that adds robustness at no clean cost (p5 +3.2, McNemar p = 0.84); larger noise hurts sitting recall."));
C.push(B("**Never clip before per-row normalization:** clipping raw values to the training range cuts the other device's legitimately offset block and drops B→A to 64.5%."));

C.push(H2("6.2 Model comparison (T3)"));
C.push(...table("T3 confirmed results: mean over 3 outer seeds × 10 stress seeds, both directions. Verdict = pre-registered rule vs the SVM reference.", ["Model", "Clean", "Stress mean", "p5", "Held-out noise", "ms / row", "Verdict"], [
  ["Logistic regression", "96.58", "—", "78.9", "—", "0.31", "worse"],
  ["RBF-SVM (reference)", "97.91", "95.03", "86.80", "93.52", "0.46", "ref"],
  ["HGB", "97.97", "95.23", "84.78", "94.05", "4.96", "worse (p5)"],
  ["XGBoost d4, 500 trees", "97.98", "95.19", "84.29", "94.03", "0.53", "worse (p5)"],
  ["stack_lr [SVM + XGB]", "98.16", "95.90", "87.24", "94.74", "0.89", "equivalent"],
  ["stack_lr [3 SVMs + HGB + XGB]", "98.23", "96.04", "87.44", "94.87", "6.9", "equivalent*"],
  ["Platt vote [SVM + XGB + noise-SVM]", "97.98", "95.55", "87.94", "94.28", "1.83", "ADOPT ×3"],
], [2700, 900, 1100, 800, 1200, 1000, 1326], { highlight: [6] }));
C.push(P("The RBF-SVM is the best single model: tree models match its clean accuracy but lose about 2.5 points of p5 under strong noise. Ensembles give small but repeatable gains: SVM + XGB stacking adds about +0.25 clean, +0.9 stress mean and +1.2 held-out noise accuracy, and a Platt-calibrated vote with a noise-trained SVM is the only family that passes the ADOPT rule on all three seeds (p5 +1.14 vs a +1.0 threshold). The margin is thin and about 300 configurations were screened on the same two devices, so we read these as real but small improvements. Bagged SVMs, LR as a member, rank averaging, margin gating and calibration on clean-only out-of-fold scores did not help. HGB adds nothing on top of XGBoost (they agree on 99.2% of rows) at 10× the cost."));

C.push(H2("6.3 Robustness to unseen corruption (T4)"));
C.push(P("The T3 stress suite only covers shifts similar to our own augmentation. T4 therefore asked which defences help against corruption types the model has **not** seen. Six candidates were screened against the plain SVM + XGB ensemble R0 (seed 0):"));
C.push(...table("T4 screening (SVM, seed 0): change in LOFO mean accuracy vs R0 and verdict.", ["Candidate", "What it adds", "Δ LOFO mean", "Verdict"], [
  ["E1 geometry", "axis-permutation augmentation + sign-invariant angle features", "−0.04", "worse (noise −3.7)"],
  ["E2 calibration", "1 physical-calibration augmentation copy", "+1.38", "ADOPT"],
  ["E3 flag → KNN", "outlier flags + KNN imputation", "+2.54", "ADOPT"],
  ["E4 group dropout", "structured missing-value augmentation", "+2.31", "worse (geometry −1.5)"],
  ["E5 family windows", "windows aligned with feature families", "−0.07", "worse (clean −1.1)"],
  ["E6 subspace ensemble", "7 SVMs on feature-group subsets", "+2.68", "equivalent (14 ms > 10 ms)"],
], [2000, 3926, 1500, 1600], { highlight: [1, 2] }));
C.push(P("The adopted pair E2 + E3 was combined into the final candidate **C_ens** and confirmed on three fresh augmentation seeds with fresh corruption seeds and the sealed family scored once (Table 7, Figure 5). C_ens passed the rule on all three seeds for the ensemble and for each member separately."));
C.push(...table("T4 confirmation, equal-weight SVM + XGB ensemble, mean of 3 seeds. Every family is scored by a model that never trained on it.", ["Model", "Clean", "Calib.", "Geometry", "Noise", "Missing", "Impulse", "Sealed F6", "LOFO mean", "ms"], [
  ["R0 (no defences)", "98.07", "88.6", "48.3", "88.1", "77.7", "80.8", "95.2", "76.68", "2.56"],
  ["T3 Platt vote recipe", "98.09", "89.5", "52.6", "88.0", "78.3", "81.4", "95.1", "78.0", "4.0"],
  ["**C_ens (submitted)**", "98.16", "88.8", "52.3", "92.1", "86.7", "86.1", "95.2", "81.18", "2.81"],
], [1826, 720, 720, 900, 720, 820, 820, 900, 950, 650], { highlight: [2] }));
C.push(...figure(`${REP}/fig_lofo.png`, 6.0, "Accuracy on each corruption family when the model never trained on it (mean of 3 seeds, both directions). The defences help most on missing values (+9.0), spikes (+5.3) and noise (+4.0), and cost nothing on clean data or on the sealed family."));
C.push(P("Clean accuracy is unchanged (98.16 vs 98.07, McNemar p ≥ 0.16 on every seed) and the sealed family F6, which was never used for any choice, is unchanged too, so the gains are not paid for elsewhere. The geometry family (swapped or flipped axes) remains the weak spot for every model at about 50%: E1 raised *seen* geometry accuracy from 56% to 88% but reduced unseen noise and missing-value accuracy, so the rule rejected it. The T3 Platt vote keeps a better worst 5% (p5 25 vs 14), driven by the harshest axis swaps, but loses 3.2 points of mean unseen accuracy."));
C.push(P("A last pre-registered attempt targeted sitting vs standing, which causes 79% of C_ens's clean errors: a binary RBF-SVM specialist that re-weights only the sit/stand probabilities. It increased the sit/stand confusions on all three seeds and lowered clean accuracy by 0.16, so it was **not adopted**; three exploratory variants (hard override, posture-only features, XGBoost specialist) were also no better."));

C.push(H2("6.4 Error analysis"));
C.push(...figure(`${REP}/fig_cm_final.png`, 4.3, "Clean cross-device confusion matrix of the submitted pipeline (A→B and B→A pooled, seed 0, 7,209 rows)."));
C.push(P("On clean data the only real failure mode is **sitting ↔ standing**: 100 of the 128 errors in Figure 6 (78%) are between these two classes (54 sit→stand, 46 stand→sit), giving recalls of 95.5% (sit) and 96.4% (stand). Walking, upstairs and downstairs are confused with each other only 25 times out of 3,302 rows, and every laying row is classified correctly. Sitting and standing differ mainly in torso orientation, which lives in a few gravity-mean and angle features (columns 40–64 and 554–560); the other gravity features (65–79) are lost with the dropped noise block, and dynamic features are nearly identical for the two static postures. This matches the literature, where sitting is the lowest-recall class on UCI-HAR [1]."));
C.push(P("Under corruption the failure modes change: **axis swaps and sign flips** (geometry) are the hardest, because they move gravity to a different axis and laying/sitting/standing become indistinguishable; **heavy spikes and missing whole sensor groups** are the next hardest, and are the ones our flag → KNN step addresses. Gains on whole feature windows are removed exactly by the window standardization, and calibration errors (F1) cost about 9–10 points."));

C.push(H2("6.5 Running time"));
C.push(...table("Single-row latency of the submitted model (1 CPU thread, median), measured from after the CSV read to after the prediction.", ["Case", "Latency"], [
  ["Clean row (fast path, no flagged cell)", "≈ 2–3 ms"],
  ["Row with missing or flagged cells (KNN search over 4,000 rows)", "≈ 12 ms"],
  ["Reading one CSV file (outside the timer)", "≈ 20 ms with pandas; replaced by a lighter reader"],
], [6026, 3000]));
C.push(P("The runtime is dominated by the SVM kernel row (10,280 support vectors × 360 features) and the 500 XGBoost rounds. The model is loaded once, a warm-up call is made before timing, BLAS threads are pinned to one, and files are sorted numerically (1, 2, …, 10, not lexicographically)."));

// ---- 7 Deployment ----
C.push(H1("7. Deployment"));
C.push(B("**infer.py <data_dir>** reads `1.csv … N.csv` in numerical order, accepts files with or without a header row and with or without a label column, times each sample from after loading to after prediction, and writes `results.txt` (one integer 0–5 per line) and `time.txt` (seconds, 3 decimals) to the working directory. Bad files never stop the run: unreadable or empty rows fall back to a default prediction."));
C.push(B("**Docker:** a `python:3.12-slim` image with pinned requirements and `xgboost-cpu`; `docker run -v $PWD/data:/data:ro -v $PWD/out:/out har /data` writes the two result files to `out/`."));
C.push(B("**HTTP API** (`api/app.py`, FastAPI): single rows, batches and CSV uploads with optional class probabilities; 11 automated tests."));
C.push(B("**Public demo (bonus)** on Streamlit Community Cloud: upload one or many CSV files, paste a row, or try labelled example rows, and see the predicted activity and class probabilities. It uses the same model file and preprocessing as `infer.py` (identical predictions on 7,209 clean and 1,500 corrupted rows). Link: [add after deployment]."));
C.push(B("**Reproducibility:** `tools/export_robust.py` refits the model on A + B and checks the exported preprocessor and predictions against the research code; `tools/make_test_folder.py` and `tools/check_outputs.py` test the full flow end to end."));

// ---- 8 Conclusion ----
C.push(H1("8. Conclusion"));
C.push(H2("8.1 Summary"));
C.push(P("We built a cross-device HAR system that needs nothing from the test device except the row being classified. The analysis found both the real device shift (an additive offset on features 15–135) and a hidden label shortcut (class-dependent noise on 65–265) that would have inflated every number by 1–2 points while failing on a new device. Per-row window standardization removes any window-wide offset and gain exactly; augmentation, outlier flagging and KNN imputation extend the protection to calibration errors, noise, spikes and missing values. The submitted SVM + XGBoost ensemble reaches 98.16% clean cross-device accuracy and 81.2% mean accuracy on corruption families it never saw, at 2–3 ms per sample."));
C.push(H2("8.2 Limitations"));
C.push(B("**Only two training devices.** All estimates come from A→B and B→A; there is no third real device to test on, and the hidden device may differ in ways none of our families cover."));
C.push(B("**Our stress tests are our own design.** The sealed family F6 and held-out noise types reduce, but do not remove, the risk that we optimised for corruption we imagined."));
C.push(B("**Axis changes are not handled** (≈ 52% under unseen geometry). Augmenting with them hurt other families under our rule."));
C.push(B("**Sitting vs standing** remains about 80% of clean errors; a dedicated specialist did not help."));
C.push(B("**Multiple comparisons.** Hundreds of configurations were screened on the same two folds; pre-registered rules, fresh confirmation seeds and the sealed family limit but do not remove selection bias, and the T3/T4 gains are small (0.1–0.3 clean, 1–5 robust points)."));
C.push(B("**If the hidden device keeps the noise shortcut**, a model that used it would score higher; we deliberately do not rely on it."));
C.push(H2("8.3 Future work"));
C.push(B("Geometry-invariant features (e.g. rotation-invariant magnitudes and sorted gravity angles) that do not cost accuracy on other families."));
C.push(B("Better sit/stand separation from orientation features, or a posture model trained on gravity features only."));
C.push(B("A light, single-sample test-time adaptation (e.g. instance-aware normalization [12]) if pooling test statistics is ever allowed."));
C.push(B("Faster inference by compiling the XGBoost trees and using a float32 SVM kernel (identical labels at about half the latency in our tests)."));

// ---- 9 Workload ----
C.push(H1("9. Workload Distribution"));
C.push(TODO("replace the names and adjust the split so it matches what each member actually did; every member must be able to explain all phases in the discussion"));
C.push(...table("Contributions by team member.", ["Member", "Code and experiments", "Report sections", "Share"], [
  ["[Name 1]", "T1: device-shift diagnosis, adversarial validation, invariance analysis, literature review", "Abstract, 1, 2, 3, Appendix A", "25%"],
  ["[Name 2]", "T2: EDA, noise-block discovery, `src/preprocess.py`, window/spread/augmentation/feature-selection ablations, stress suite", "3.3, 5.1–5.4, 6.1", "25%"],
  ["[Name 3]", "T3: nested CV harness, SVM/HGB/XGBoost tuning, ensembles, leakage checks, final A+B fit", "4, 6.2, 6.4", "25%"],
  ["[Name 4]", "T4: corruption study, robust preprocessor, `infer.py`, Docker, API, Streamlit demo", "6.3, 6.5, 7, 8", "25%"],
], [1500, 4326, 2200, 1000]));

// ---- References ----
C.push(H1("References"));
const refs = [
  "D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in Proc. ESANN, 2013.",
  "A. Stisen et al., “Smart devices are different: Assessing and mitigating mobile sensing heterogeneities for activity recognition,” in Proc. ACM SenSys, 2015.",
  "I. Gulrajani and D. Lopez-Paz, “In search of lost domain generalization,” in Proc. ICLR, 2021.",
  "Y. Ganin et al., “Domain-adversarial training of neural networks,” Journal of Machine Learning Research, vol. 17, 2016.",
  "B. Sun and K. Saenko, “Deep CORAL: Correlation alignment for deep domain adaptation,” in ECCV Workshops, 2016.",
  "E. Rosenfeld, P. Ravikumar and A. Risteski, “The risks of invariant risk minimization,” in Proc. ICLR, 2021.",
  "W. Lu, Y. Zhu and J. Wang, “HAROOD: A benchmark for out-of-distribution generalization in sensor-based human activity recognition,” arXiv:2512.10807, 2025.",
  "Y. Cai, B. Guo, F. Salim and Z. Hong, “Towards generalizable human activity recognition: A survey,” arXiv:2508.12213, 2025.",
  "A. Chakma, A. Z. M. Faridee, I. Ghosh and N. Roy, “Domain adaptation for inertial measurement unit-based human activity recognition: A survey,” arXiv:2304.06489, 2023.",
  "Y. Li, N. Wang, J. Shi, J. Liu and X. Hou, “Revisiting batch normalization for practical domain adaptation,” arXiv:1603.04779, 2016.",
  "D. Wang, E. Shelhamer, S. Liu, B. Olshausen and T. Darrell, “Tent: Fully test-time adaptation by entropy minimization,” in Proc. ICLR, 2021.",
  "T. Gong et al., “NOTE: Robust continual test-time adaptation against temporal correlation,” in Proc. NeurIPS, 2022.",
  "A. Kos, S. Tomažič and A. Umek, “Evaluation of smartphone inertial sensor performance for cross-platform mobile applications,” Sensors, vol. 16, 2016.",
  "A. Das, N. Borisov and M. Caesar, “Exploring ways to mitigate sensor-based smartphone fingerprinting,” arXiv:1503.01874, 2015.",
  "J. L. Ba, J. R. Kiros and G. E. Hinton, “Layer normalization,” arXiv:1607.06450, 2016.",
  "D. Ulyanov, A. Vedaldi and V. Lempitsky, “Instance normalization: The missing ingredient for fast stylization,” arXiv:1607.08022, 2016.",
  "Y. Wu and K. He, “Group normalization,” in Proc. ECCV, 2018.",
  "T. Rakthanmanon et al., “Searching and mining trillions of time series subsequences under dynamic time warping,” in Proc. ACM SIGKDD, 2012.",
  "R. J. Barnes, M. S. Dhanoa and S. J. Lister, “Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra,” Applied Spectroscopy, vol. 43, 1989.",
  "N. Bento et al., “Comparing handcrafted features and deep neural representations for domain generalization in human activity recognition,” Sensors, vol. 22, 2022.",
  "A. Ravi, “Stacked generalization for human activity recognition,” arXiv:2009.10312, 2020.",
  "T. T. Um et al., “Data augmentation of wearable sensor data for Parkinson’s disease monitoring using convolutional neural networks,” in Proc. ACM ICMI, 2017.",
  "J. Pan, V. Pham, M. Dorairaj, H. Chen and J.-Y. Lee, “Adversarial validation approach to concept drift problem in user targeting automation systems at Uber,” arXiv:2004.03045, 2020.",
];
refs.forEach((r, i) => C.push(new Paragraph({ spacing: { after: 60 }, indent: { left: 500, hanging: 500 }, children: [new TextRun({ text: `[${i + 1}]\t`, size: 19 }), new TextRun({ text: r, size: 19 })], tabStops: [{ type: "left", position: 500 }] })));

// ---- Appendix ----
C.push(H1("Appendix A. Invariance of Per-Row Window Standardization"));
C.push(P("Let x be one feature vector and G a window of m ≥ 2 feature indices, with sub-vector x_G. Define per-row centering c(x_G) = x_G − med(x_G)·1 and per-row standardization s(x_G) = c(x_G) / σ(x_G), where σ is the standard deviation over the window."));
C.push(P("**Proposition.** For any scalar offset b and any scalar gain a > 0: (i) c(x_G + b·1) = c(x_G); (ii) if σ(x_G) > 0, s(a·x_G + b·1) = s(x_G). Consequently any classifier applied to the standardized windows gives the same prediction for x and for its shifted version."));
C.push(P("**Proof.** The median is affine-equivariant for a > 0: med(a·x_G + b·1) = a·med(x_G) + b, because an increasing affine map preserves the order of the entries. (i) With a = 1, c(x_G + b·1) = x_G + b·1 − (med(x_G) + b)·1 = c(x_G). (ii) Let y = a·x_G + b·1. Then y − med(y)·1 = a·c(x_G), and σ(y) = a·σ(x_G) > 0, hence s(y) = a·c(x_G) / (a·σ(x_G)) = s(x_G). ∎  This is the invariance stated for Layer Normalization [15], restated for a feature window; numerically it holds to within 10⁻⁹ in our unit tests."));
C.push(P("**What it does not cover.**"));
C.push(B("Offsets that differ per column: only their shared part is removed; the residual is each column's deviation from the window mean offset (small on our data: sd 0.053 around −12.50)."));
C.push(B("Noise that differs per column, and realistic sensor gain, which scales means and FFT magnitudes by g, energies by g² and leaves correlations unchanged, so a mixed window sees no single scalar a. This is why we add physical-calibration augmentation."));
C.push(B("Negative gains (axis sign flips), which change the sign of the standardized window — the geometry family."));
C.push(B("Row statistics that depend on the class: if a window contained the noise columns 65–265, dividing by σ would inject label information. This is why the window boundaries respect the dropped block."));
C.push(B("Shifts on features outside the windows' assumptions; we rely on augmentation and measure them with the stress tests."));

// ============================ DOCUMENT ============================
const doc = new Document({
  creator: "Team 13", title: "Robust Human Activity Recognition Across Unseen Devices",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 44, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 200 }, alignment: AlignmentType.CENTER } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, color: "404040" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } } ] },
    { reference: "num1", levels: [ { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } } ] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Team 13 — Robust HAR — page ", size: 17, color: "7F7F7F" }), new TextRun({ children: [PageNumber.CURRENT], size: 17, color: "7F7F7F" })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT, b.length); });
