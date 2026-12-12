# T4 pre-registration: robustness to unseen corruption

Written 2026-12-11, **before any candidate other than the reference smoke run (R0 SVM, A→B, confirm-style seeds, not used for any decision) was evaluated.** The SHA-256 of this file is printed in every run log (`run.py`). Code: `feat.py`, `corrupt.py`, `prep.py`, `t4h.py`, `run.py`, `analyse.py`.

## Data and leakage rules
- Outer split: leave one device out (A→B, B→A). The test device is used only for the reported numbers.
- Everything fitted (scaler, windows' floors, flag thresholds, KNN bank, models) is fitted on the training device. Augmented copies are generated from training rows only.
- Each test row is transformed alone. Nothing is pooled across test rows.
- Corruption severities are scaled by **training-device** column statistics (`ref_stats`).
- Model hyperparameters are frozen at the T3 values: SVM RBF C=2³, γ=2⁻⁸, input clip ±2; XGB depth 4, lr 0.2, 500 trees. Option values (flag margin 0.25, KNN k=10, extra-copy recipes) are fixed below. **No hyperparameter or option is chosen by looking at the test device.**

## Corruption families (test world, `corrupt.py`)
Five families with five severities each, scored at 4 corruption seeds (screening) or 6 fresh seeds per aug seed (confirmation), both directions:

| Family | Content | Severities |
|---|---|---|
| F1 calibration | per-column offsets N(0, s·sd), physical per-sensor gain (L: g(f+1)−1, E: g²(f+1)−1, S: g·f; log₂g ~ U(−s, s)), accelerometer axis bias N(0, 0.5 s) on gravity mean/max/min and the matching angle | s = 0.2 … 1.0 |
| F2 geometry | signed axis permutations: flip 1 axis, swap 2, flip+swap, flip 2, random signed permutation | 5 kinds |
| F3 noise | Gaussian / Laplace / t3 (by seed), per-row level s·U(0.5, 1.5)·sd, per family×type factor ~ logU(0.5, 2) | s = 0.1 … 1.0 |
| F4 missing | NaN on ~s of the kept cells per row: iid / whole family×type groups / whole coarse groups (by seed) | s = 0.1 … 0.7 |
| F5 impulse/range | spikes ±U(5, 20)·sd at rate s, plus (by seed) nothing / stuck columns / saturation | s = 0.005 … 0.1 |
| **F6 sealed** | sampling-rate surrogate (band-energy shift, meanFreq, maxInds), drift along row order, column permutation | s = 0.2 … 1.0 |

**F6 is never used for augmentation or any choice. It is scored once, at confirmation.**

## Leave-one-family-out (LOFO)
Training recipes are lists of augmented copies made of tagged primitives: `aff` (group gain/offset, F1), `cal` (physical calibration, F1), `geo` (geometry, F2), `nσ` (noise, F3), `drop` (structured NaN, F4). For each family f in F1–F5:
- if the recipe contains f primitives, f is scored by a model **retrained without them**;
- otherwise f is scored by the full model (f is unseen by construction).

**U_f** = mean accuracy on family f over severities, seeds and both directions from that model ("unseen"). **S_f** = same from the full model ("seen", reported only). LOFO mean = mean of U_F1…U_F5. p5 = 5th percentile of all unseen cells (family, severity, seed, direction).

## Candidates (one primary configuration per experiment; variants are sensitivity checks and cannot be selected)
Base recipe `BASE` = 3 copies: aff+n0.05, aff+n0.05, aff+n0.5 (= T3 mix0.5). Reference **R0** = BASE, current preprocessing.

| ID | Experiment | Primary configuration | Sensitivity variants |
|---|---|---|---|
| E1 | geometry augmentation + sign-invariant angles | BASE + 1 copy geo+aff+n0.05; append sorted \|angle(X/Y/Z, g)\| | E1r (replace signed angles), E1g (no invariant features) |
| E2 | physical calibration augmentation | BASE + 1 copy cal+n0.05 | — |
| E3 | flag → NaN → impute | robust window z outside training [q0.0005, q0.9995] ± 0.25 width → NaN; KNN impute (k=10, bank = training originals) | E3m (impute training mean) |
| E4 | structured group-dropout augmentation | BASE + 1 copy drop+n0.05; KNN impute of NaN | E4m (mean impute) |
| E5 | family-aligned windows | one window per family × gain type × offset region | — |
| E6 | group-subspace ensemble | E3 preprocessing; 7 SVMs (all features + leave-one-group-out over t_acc, t_grav, f_acc, f_gyro, f_mag, angle); a member is skipped on a row when ≥30% of a group it uses is missing/flagged; majority vote | — |

E1–E5 are run with the SVM and with XGB; E6 is SVM-only by construction. Each is compared with R0 **of the same model kind**.

## Decision rule (vs R0, same model kind, screening seed 0)
- (a) clean: mean clean accuracy ≥ ref − 0.3, or exact McNemar p ≥ 0.05 (both directions pooled);
- (b) LOFO mean ≥ ref + 1.0;
- (c) no family worse: min over f of (U_f − ref U_f) ≥ −1.0;
- (d) sit and stand clean recall each ≥ ref − 1.0;
- (e) single-row latency of the full model ≤ 10 ms (median, 1 thread).

**ADOPT** = (a)–(e). **ADOPT-S** (seen-only gain) = (a), (c), (d), (e) + seen mean over F1–F5 ≥ ref + 1.0 + LOFO mean ≥ ref − 0.3. **EQUIV** = (a), (c), (d) hold, otherwise **WORSE**.

## Combination and confirmation
1. Final candidate = union of all ADOPT / ADOPT-S primaries (recipe copies concatenated, preprocessing options merged; E6 only if it is itself ADOPT). If the union is not ADOPT/ADOPT-S at screening, fall back to the primary with the highest LOFO mean among those that are (labelled as an outer-data choice).
2. Confirmation: R0 and the final candidate, SVM and XGB, plus an equal-weight ensemble (XGB probabilities + softmax of the SVM's one-vs-rest decision values; no tuning), on aug seeds 0, 1, 2 with **fresh** corruption seeds and **F6 scored once**. Extra clause at confirmation: (f) F6 mean ≥ ref − 0.3.
3. A label-permutation run of the final candidate must stay at chance.
4. All screened configurations are listed in the results, with screening vs confirmation numbers.

## Addendum after screening (2026-12-11, written after seeing seed-0 screening results)
Screening verdicts (primaries): SVM — E2 ADOPT, E3 ADOPT, E6 ADOPT, E4 WORSE (geometry −1.5), E1 WORSE, E5 WORSE. XGB — E2, E3, E4 ADOPT, E1 WORSE, E5 WORSE.
The rule did not say how to combine across model kinds, so the union is taken per kind: **C_svm** = E2+E3+E6, **C_xgb** = E2+E3+E4, and the ensemble **C_ens** uses the pipeline adopted for both kinds (E2+E3). Each combination is screened once against R0 of the same kind (R0 ensemble for C_ens) before confirmation. E1 (geometry) is not adopted under the rule, although its seen geometry accuracy rises 56→88 (SVM) and 43→93 (XGB); this is reported, not used.

## Addendum 2 after combination screening (2026-12-11)
- Latency (idle machine, 1 thread, clean rows): E6 / C_svm subspace ensemble 13.7–14.2 ms > 10 ms → clause (e) fails → EQUIV, not adopted. The SVM combination therefore reduces to E2+E3, which is the C_ens pipeline.
- C_ens (equal-weight SVM+XGB, E2+E3) ADOPT vs R0 ensemble; C_xgb (E2+E3+E4) ADOPT vs R0 XGB.
- An SVM on the C_xgb pipeline was produced by an aborted launch (not planned). It is moved to `results/units/screen_unplanned/` and reported only as an observation.
- **Confirmation set (fixed now):** R0 and C_ens with svm, xgb and ens; C_xgb with xgb. Aug seeds 0, 1, 2; fresh corruption seeds; F6 scored once. The deployable final model is C_ens (ens) if it is ADOPT on the confirmation seeds; otherwise R0 stays.

## Addendum 3: sit/stand specialist (2026-12-12, written BEFORE any specialist run)
Motivation: on clean data, sit<->stand confusions are 79% of the final ensemble's errors (C_ens ens confirmation).
**Primary design (the only one eligible for adoption) — SS1:**
- Base model = C_ens ens, unchanged (same recipe, Prep, seeds).
- Specialist = binary RBF SVM (C=8, gamma=2^-8, clip ±2: the T3 values, no tuning) on all kept transformed features,
  trained on the sitting/standing rows of the SAME augmented training set (so in a LOFO unit it also lacks the held family).
- Combination, per row: only if the ensemble's top class is sitting or standing, keep P(sit)+P(stand) fixed and set
  the standing share to q = 0.5 * P(stand)/(P(sit)+P(stand)) + 0.5 * sigmoid(2 d), d = specialist decision value
  (the same softmax-of-OvR treatment the ensemble already uses for its SVM). Other rows are untouched.
**Exploratory variants (reported, never adopted):** SS1h = hard override (specialist decides sit vs stand);
SS2 = SS1 on posture features only (t_acc, t_grav, angle groups; gamma = 2^-8 × 360/d); SS3 = binary XGB (T3 settings) instead of the SVM.
**Rule vs C_ens ens (confirmation protocol: aug seeds 0, 1, 2; fresh corruption seeds; F6 once). ADOPT iff all hold:**
- (s1) clean mean over 3 seeds ≥ ref + 0.2, and sit+stand confusions lower than ref on every seed;
- (s2) sit and stand clean recall each ≥ ref − 1.0 (seed mean);
- (s3) LOFO mean ≥ ref − 0.3 and no family U_f (F1–F5) below ref − 1.0 (seed means);
- (s4) F6 ≥ ref − 0.3; (s5) single-row latency ≤ 10 ms.
Otherwise C_ens stays. No screening phase and no variant selection: SS1 is the only candidate.

## Addendum 4: ridge rebuild of the dropped columns 65–265 (2026-12-12, written BEFORE any RF run)
Motivation: T2 (`research/t2_noise/`) found that replacing the dropped noisy block by a ridge prediction from the clean
columns ("c1_regfill") gave +0.08 to +0.59 clean over dropping, leak-free by construction, but on the early pipeline,
one seed and no significance test. This addendum re-tests it on the deployed pipeline.
**Primary design (the only one eligible) — RF1 = C_ens + ridge rebuild:**
- Same recipe, Prep options and seeds as C_ens.
- Ridge (alpha = 10, the T2 value, no tuning), fitted on the ORIGINAL training-device rows only:
  input = the final 360 transformed features Z (after flag / KNN impute / clip); target = raw columns 65–265, with the
  per-row median of columns 15–64 subtracted from columns 65–135 (the T2 offset fix). Labels are never used.
  The noisy cells are never read at transform time.
- Appended features = (ridge(Z) − training mean) / training sd, clipped ±10 (mean / sd from the original rows).
- SVM gamma scaled to keep the kernel scale: 2^-8 × 360/561 (precedent: SS2). C, XGB settings unchanged.
**Rule vs C_ens ens (confirmation protocol: aug seeds 0, 1, 2; the same fresh corruption seeds; F6 once). ADOPT iff all:**
- (r1) clean mean over 3 seeds ≥ ref + 0.2, and exact McNemar (both directions pooled, per seed) p < 0.05 in favour of RF1 on at least 2 of the 3 seeds
  (seeds are not pooled: they share the same test rows);
- (r2) sit and stand clean recall each ≥ ref − 1.0 (seed mean);
- (r3) LOFO mean ≥ ref − 0.3 and no family U_f (F1–F5) below ref − 1.0 (seed means);
- (r4) F6 ≥ ref − 0.3; (r5) single-row latency ≤ 10 ms.
Otherwise C_ens stays. Only the ensemble (the deployed model) is run; no variants, no screening phase.

## Addendum 5: keeping the noisy columns 65–265 (2026-12-12, written BEFORE any K1 run; descriptive, never adoptable)
Question: what does dropping 65–265 cost compared with a team that keeps them? K1 is measured, not eligible for adoption,
because it can read the class-dependent noise level (the label shortcut found in T1/T2).
**K1 = C_ens + the raw columns 65–265 appended:** same recipe, options and seeds as C_ens; the appended block is the raw
columns with the T2 offset fix (per-row median of cols 15–64 subtracted from cols 65–135), standardized with training-device
mean / sd, clipped ±10, NaN → 0. It is not flagged or imputed, and augmentation does not touch it (as for a team that keeps
the columns unchanged). SVM gamma 2^-8 × 360/561, as RF1.
**Extra tests on the clean held-out device (full model only), labels used only to build the scenario, as T2:**
- L1: 5 random derangements π of the classes; each row gets added N(0, σ_π(y)² − σ_y²) noise on 65–265 where positive;
- L2: every row raised to the class-5 noise level (add N(0, σ_5² − σ_y²));
  σ_k estimated on the TRAINING device from the 13 duplicate pairs (cols 200–212 vs 213–225).
**Corruption parity:** the T4 families corrupt only the 360 kept columns, which favours K1. For K1 we also report F3 / F4 / F5
with the same family applied to 65–265 as well (separate RNG stream, training-device column sd; F3 noise level s·U(0.5,1.5)
per row, F4 missing fraction s, F5 spikes ±U(5,20)·sd at rate s). F1 / F2 / F6 have no unambiguous analogue on that block
and are reported with the block untouched (favourable to K1).
Reported vs C_ens: clean (+ McNemar per seed), per-family U_f, LOFO mean, F6, L1, L2, sit/stand recall.

## Addendum 6: K1 on a device with NO class-dependent noise in 65–265 (2026-12-12, written BEFORE the run; descriptive)
Question (LLM-council follow-up): what does K1 (keep the block) score if device C has no injected noise in 65–265?
Our data always carries the noise, so the noise-free block is replaced by a stand-in on the clean held-out device:
- **N0a (flat):** every row's block set to the training-device mean of the offset-fixed block (zero spread, i.e. no noise);
- **N0b (rebuilt):** every row's block set to a ridge (alpha 10) rebuild from the row's raw clean columns, offset-fixed and
  standardized (the T2 c1_regfill recipe), fitted on the training device: a noise-free estimate of the natural values.
In both, the offset of the test device is re-added to cols 65–135 (row median of cols 15–64), so K1's offset fix sees a
consistent row. Models: K1 full models refitted exactly as in the K1 confirmation (aug seeds 0, 1, 2; both directions);
the refit must reproduce the stored K1 clean predictions (check). C_ens never reads the block, so its accuracy is its clean
accuracy (98.16). Reported: accuracy per scenario and the distribution of K1's predicted classes. No decision rule: K1 is
not eligible for adoption (Addendum 5).

## Addendum 7: benchmark of the Pattern-repo LightGBM (PLG) (2026-12-12, written BEFORE the run; descriptive)
Model: the recipe of /home/elhussienawad/Pattern (commit d9e38f0, copied to pattern_lgbm/): raw columns 266–560 only ->
LGBMClassifier(n_estimators 120, lr 0.1, num_leaves 15, subsample 0.8 freq 1, colsample_bytree 0.3, n_jobs 1),
no augmentation, no preprocessing. The shipped pickle was fitted on A+B, so it cannot be scored on A or B; the recipe is
refitted per direction (train one device, test the other). Recipe check: a refit on A+B (random_state 42) must reproduce
the pickle's predictions. Seeds: random_state = 42 + i for seed i in 0, 1, 2, with the same corruption seeds as the T4
confirmation (100+10i, +500 for B->A); families F1–F5 and the sealed F6, all unseen (no augmentation). Also: L2 / flat-block
checks (expected identical predictions, as it never reads 0–265), McNemar vs C_ens per seed, single-row latency.
Compared with C_ens, RF1, K1. No decision rule.

## Addendum 8: MIX = C_ens + Pattern LightGBM soft vote (2026-12-12, written BEFORE the run)
Motivation: Addendum 7 showed opposite strengths (PLG better on geometry/impulse and p5, C_ens better on calibration/missing).
MIX = 0.5 × C_ens ensemble probabilities (unchanged recipe, its own augmentation/prep/LOFO units) + 0.5 × PLG predict_proba
(PLG recipe as Addendum 7: raw cols 266–560 of the ORIGINAL training rows, random_state 42 + seed). Weight 0.5 fixed, not tuned.
Same protocol as C_ens confirmation: 3 aug seeds, both directions, LOFO units for F1 and F3, sealed F6. Check: the Ens part's
clean predictions must reproduce stored C_ens. Rule vs C_ens (all must hold to ADOPT):
- m1 clean >= ref - 0.2, and McNemar p < 0.05 in C_ens's favour on at most 1 of 3 seeds (seeds not pooled);
- m2 sit and stand recall >= ref - 1;
- m3 mean F1–F5 >= ref + 0.5, and no family below ref - 1;
- m4 F6 >= ref - 0.3;
- m5 single-row latency <= 10 ms.

## Addendum 9: new sealed family F7, then MIX2 and SL2 (2026-12-12, written BEFORE any F7 score and before the runs)
**F7 (sealed 2)**, in corrupt.py (sha256 of corrupt.py at sealing: dea594c5ac3c6dd82c7b2ccbaebbf1ab275f66d141e4efcb8e2c724fb875299e). Three kinds by seed % 3, severity s = 0.2..1.0,
acting on the 360 kept columns only, scaled by training statistics: (0) per-row sensor dropout: a fraction 0.5 s of rows,
one random sensor (acc or gyro) reports its training-median ("idle") value + 0.05 sd jitter; (1) quantization to a step of
0.5 s training sd per column; (2) per-row physical gain per sensor, g = exp(N(0, 0.35 s)). Smoke-tested for shape/finite only;
no model scored. F7 is never used for augmentation or for any choice; it is scored ONCE, after the selection below.
F6 is no longer sealed for anything derived from MIX (it was seen in addendum 8): reported for MIX2/SL2, not used in decisions.

**Candidates** (fixed 0.5/0.5 weights, no tuning), both with the C_ens recipe (augmentation, Prep flag 0.25 + KNN):
- LGBp = Pattern LightGBM (raw cols 266–560, addendum-7 hyperparameters, random_state 42+seed) trained on the candidate's
  augmented raw rows (so it gets the calibration/noise augmentation and the LOFO hold-outs); at test, cells flagged by the
  C_ens Prep rule are set to NaN and filled by raw-space KNN (10 nearest ORIGINAL training rows over observed cols 266–560).
- **MIX2** = 0.5 C_ens probabilities + 0.5 LGBp. Check: its C_ens part must reproduce the stored C_ens clean predictions.
- **SL2** = 0.5 SVM (the C_ens SVM, softmax of OvR scores) + 0.5 LGBp (no XGB).

**Gate vs C_ens** (each candidate): g1 clean >= ref - 0.2 and McNemar p < 0.05 in C_ens's favour on at most 1 of 3 seeds;
g2 sit and stand recall >= ref - 1; g3 mean F1–F5 >= ref + 0.5 and no family F1–F5 below ref - 1; g5 latency <= 10 ms.
**Selection** among gate-passers: highest clean accuracy; if within 0.10, higher mean F1–F5.
**F7, opened once**: full models of C_ens, MIX, PLG (as PLGm), MIX2, SL2 scored on F7 (3 seeds, both directions). The selected
candidate is ADOPTED as the recommended model only if its F7 >= C_ens F7 - 0.3. If none passes the gate, nothing is adopted
(F7 is still reported for all).
