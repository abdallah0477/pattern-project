# Route damaged rows to an invariant specialist

**Don't make C_ens itself invariant. Instead, add a per-row detector that recognises a broken input geometry or a censored input range, and hand only those rows to a specialist member built on invariant, spectral-only features.** That is the best-supported way to make C_ens stand out on unseen corruption. The repo already holds the evidence for each half. A LightGBM that sorts every per-axis triplet (step S2) raised unseen geometry accuracy from **64.9 to 95.0 %** with no geometry augmentation. Used as the whole model, it cost **3.0 clean points, 5.6 / 7.1 points of sit / stand recall, and 13 points on calibration**. MIX2's spectral-only member holds **97 % under saturation, where C_ens falls to 78 %**. Making the main model invariant, as the earlier E1 geometry augmentation did, keeps failing the "no family worse" clause, because it trades geometry for noise and calibration. A gate keeps C_ens's clean, calibration and missing-data strengths on undamaged rows. Its clean cost is set by its false-positive rate: about 0.1–0.3 points if it fires on 1–3 % of clean rows (my estimate, to be measured). Two weak spots need their own fixes. Missing whole groups calls for reduced XGBoost models trained without the posture group, because LOFO forbids crediting NaN-augmentation on F4. Large calibration offsets have no strong per-row remedy: per-column random offsets cannot be undone from one row. The loss of columns 65–265 cannot be undone either. What can be rebuilt is axis-free motion level and a second, cross-group view of gravity, and the plan below builds both from kept columns. Every ranking here is a prior. The honest number comes from a new sealed family (F10), because F6–F9 have already been opened.

## Two shared inputs explain four of the five weak spots

The C_ens weak spots are not independent bugs. The review ranks them as follows ([cens_weakspots.md](../research/t4_robust/results/cens_weakspots.md)):

| Weak spot | C_ens | Comparison |
|---|---|---|
| F2 axis swaps (levels 1, 2, 4) | **26–40 %** (stand recall 10–27) | MIX2 53–58 % |
| F5 saturation | **78 → 63 %** across levels | MIX2 97 → 80 % |
| F4 whole-group missingness | **79 → 67 %** (sit 54 → 48) | |
| F1 calibration, levels 3–4 | **85 → 80 %** | |

Averaged over levels, C_ens scores 52.3 on unseen F2 and 86.1 on F5. Its p5 is **14.3**, against MIX2's 48.7 ([conclusions_mix2.md](../research/t4_robust/results/conclusions_mix2.md)).

The failures concentrate where both members read the same signed, absolute-level columns: time-domain 0–64 and the angle columns 554–560. Since 65–265 was dropped, these are the only time-domain columns left. The **gravity direction that separates lay from sit/stand on a waist phone lives in only about 25 signed columns** (40–42, 49–54, 558–560). A signed axis permutation rewrites them. Clipping into the pooled-class training band pushes lay and stand onto sit, the class nearest the band centre. That fits the observed "sit 99–100 %, lay 61 → 1 %" pattern. RBF distances shrink toward the pooled centre, and XGBoost's extreme-threshold splits are never crossed. **Both members fail together, so no fusion rule applied to the current pair can fix F2 or F5.** With two members that agree on "sit", every rule returns sit. The sum rule is the classical robust default ([Kittler et al. 1998](https://people.cs.pitt.edu/~chang/231/y14/combineclassifier.pdf)), and median or trimmed fusion only becomes meaningful with three or more members whose inputs differ.

A detail of the T4 E3 rule explains why the existing flag-and-impute step does not help on saturation. E3 flags a cell only when it falls *outside* the training [q0.0005, q0.9995] band widened by 0.25 ([PREREG.md](../research/t4_robust/PREREG.md)). Clipped values sit *inside* the band by construction, so they are never flagged and never imputed. That is my inference from the rule, and it matches "E2/E3 do not help" in the weak-spot table. Saturation therefore needs a detector of the opposite kind: one that flags rows with *too few* extreme cells, not too many.

The group structure behind F2 is exact and cheap. In `feat.py::_geometry`, a signed permutation acts on the kept vector in closed form, with one rule per column type:

| Column type | Effect of the permutation |
|---|---|
| Dispersion, energy and spectral columns | Permuted only |
| Means | Permuted and sign-flipped |
| Max/min | Swap roles under a flip |
| Correlations | Pick up s_i·s_j |
| Angle(X/Y/Z, g) | Flip sign |
| f*Mag blocks and angles 554–557 | Unchanged |

About **59 kept columns are fully invariant**, about 280 are sign-invariant but permuted, and about 25 are signed and permuted (column audit in the geometry notes). All 48 transformed copies of a test row can therefore be generated per row, with no pooled statistics. That makes per-row detection, repair and averaging over the group feasible.

## Invariance pays on geometry but charges sit/stand and calibration

The external literature gives a consistent price list for orientation invariance, measured against a fixed-orientation reference:

| Approach | Accuracy cost (points) |
|---|---|
| Random rotation, no transform | 21–32 |
| Euclidean norm only | 13.5–18.8 |
| Along/perpendicular to gravity | 12.2 |
| SVD-based transform | 7.6–8.4 |
| Earth frame + differential quaternion | 4.7 |

Sources: [Yurtman & Barshan 2017](https://www.mdpi.com/1424-8220/17/8/1838); [Yurtman et al. 2018](https://www.mdpi.com/1424-8220/18/8/2725). The loss lands on static postures. In the 2018 study, stationary activities fell from **81.2 % to 42.6 %** under random rotation, and the best invariant method recovered only **66.8 %**. Sitting was mostly confused with lying, because invariance discards the gravity cue that distinguishes postures ([Yurtman et al. 2018](https://www.mdpi.com/1424-8220/18/8/2725)). The best methods need raw sequences, which C_ens does not have, so these numbers are an upper bound on what feature-level invariance can achieve.

The repo's own experiments are better evidence, because they use the same features, devices and protocol.

**Making the main model invariant failed the gates three times.** In each case it gained on geometry and lost elsewhere:

| Experiment | What it did | Geometry | Losses elsewhere |
|---|---|---|---|
| E1 | Appended sorted \|angle\| features and one geometry-augmented copy | Seen geometry: SVM 56 → 88, XGB 43 → 93 | Unseen noise −3.7 / −4.0, calibration −1.2 / −1.6 → WORSE under the "no family worse" clause |
| S2 (LightGBM) | Replaced every per-axis triplet by its sorted values, no geometry augmentation | **Unseen F2 95.0 (+30.1), p5 +10.5** | Clean −2.96, sit −5.6, stand −7.1, F1 −13.1, F3 −9.9 → rejected |
| S3 (log-ratio features) | Gain-cancelling, level-free features | Small | Clean +0.01; F1 +0.18, p5 +4.0. Neutral, too small to pass |

Sources: [screen_table.md](../research/t4_robust/results/screen_table.md), [PREREG.md](../research/t4_robust/PREREG.md), [lg_steps.md](../research/t4_robust/results/lg_steps.md).

S2 sorted each block independently, which also destroys cross-block links. One such link is "the axis carrying gravity is the axis carrying the walking spectrum". This fits the notes' prediction that a single shared canonical permutation should beat independent sorting. **The feared "invariance makes lay and stand indistinguishable" limit is softer than the literature suggests:** S2 kept sit and stand near 89 % without any gravity direction. Body-to-gravity angles (554–557) and motion spectra still carry much of the posture signal.

Two other in-repo facts narrow the target. First, continuous tilts are already harmless. On the sealed F9 tilt kind (rotations up to 45°), C_ens scored **96.2 %** ([mix3.md](../research/t4_robust/results/mix3.md)). Only discrete 90° swaps and flips are catastrophic. Second, augmentation that resembles the test corruption predicts the gain, and augmentation tuned for one benchmark degrades on new corruptions ([Mintun et al. 2021](https://arxiv.org/abs/2102.11273)). TTA can also flip correct predictions to wrong ones when the policy does not match training ([Shanmugam et al. 2021](https://arxiv.org/abs/2011.11156)). Together these push away from making the main model invariant, and toward an architecture where invariance is switched on only for rows that need it.

## A per-row gate keeps clean accuracy while borrowing the specialist's robustness

**The top candidate is a gated specialist.** C_ens stays unchanged on rows that look intact. A specialist built on invariant and spectral features takes over rows that a per-row detector marks as geometrically implausible or range-censored. This is the dynamic-selection idea ([META-DES](https://arxiv.org/pdf/1810.01270)), with the competence estimate taken from input diagnostics rather than a labelled selection set, which cannot overfit a DSEL. It is also the Learn++.MF logic of voting only among members whose inputs are unaffected ([Polikar et al. 2010](https://users.rowan.edu/~Polikar/RESEARCH/PUBLICATIONS/pr10.pdf)).

**The gate has two detectors.** The geometry detector computes all 48 `_geometry` copies of the row. It then scores the plausibility margin: the kNN distance of the identity copy to the 4,000-row training bank that E3 already uses, minus the best distance among the other 47 copies. A permuted row should match training better after some non-identity element. This works especially for dynamic rows, whose per-axis spectra identify the vertical axis. The saturation detector counts the cells outside the training [q0.5 %, q99.5 %] band (D1). Clean rows carry several such cells. Clipped rows carry none. Spikes and offsets raise the count, so a two-sided test separates censoring from impulse. Both thresholds are set to a pre-registered false-positive rate (1 %) on held-out *clean training-device rows* (inner CV), never on a corruption family. A third detector based on learned within-family consistency residuals (D3) is the most transferable, but it is untested. It should be an exploratory variant. The common-edge-position detector (D2), which reads the exact clip fraction, works near-perfectly on F5 only because it knows the primitive. It may be reported as an upper bound but never adopted.

**The specialist should be an existing, already-measured recipe, not a new tuned model.** LG_s from step S2 fits: unseen F2 95.0, F5 90.6, clean 95.0, leak-block check passed. A shared-canonical-permutation variant with a soft frame over near-tied gravity axes can be a pre-registered sensitivity check. Frame averaging over a small input-dependent set is the principled fix for canonicalisation discontinuities ([Ma et al., NeurIPS 2024](https://arxiv.org/abs/2405.18378)).

**The main risk is the gate firing on the wrong rows.** The specialist is much worse than C_ens on calibration (71.9 vs 85.1) and noise (80.6 vs 90.5). Any gate firing under F1 or F3 therefore costs accuracy and threatens the "no family worse" clause. The plausibility *margin* should be robust here: noise moves all 48 copies away from training roughly equally. The plan must still report firing rates per family, as the translator study did: 0.000 % on clean rows, 21 % at the worst F4 level ([tr.md](../research/t4_robust/results/tr.md)).

**Latency is tight.** C_ens runs at **2.69 ms**, MIX2 at 8.79 ms, and the budget is 10 ms. MIX3 failed at 12.15 ms ([conclusions_mix2.md](../research/t4_robust/results/conclusions_mix2.md); [mix3.md](../research/t4_robust/results/mix3.md)). Running the specialist only when the gate fires keeps the median near C_ens plus the detector cost. The detector's 48×4,000 distance computation must be measured. If it is too slow, it can be restricted to the roughly 60 signed and axis-specific columns.

**The second candidate is orientation repair.** It reuses the same machinery without a specialist: pick the most plausible of the 48 copies and feed it to the *unchanged* C_ens. This is the only option that keeps C_ens's clean accuracy exactly, because the identity wins whenever the row looks intact. It needs no retraining and can be scored on stored models immediately. Its weakness is static rows: a permuted "stand" can be a perfectly plausible "lay". It has no literature support, so its value is an empirical question. If it works on dynamic rows and fails on static ones, the hybrid follows: repair, then route only the residually implausible static rows to the specialist.

Full 48-element test-time averaging comes last among the geometry options. Averaging a model trained only on unpermuted data over 47 out-of-distribution copies will hurt clean accuracy. Training on the orbit instead brings back E1's cross-family trade-off. It would also cost 48 inferences per row unless batched.

## Saturation, missing groups and calibration need different fixes

**Saturation is the most fixable weak spot after geometry, with the clearest evidence.** The same gate already routes censored rows to a spectral member, and that member's 97 % at saturation level 0 is measured ([cens_weakspots.md](../research/t4_robust/results/cens_weakspots.md)). Inside C_ens, the complementary fix is to treat pinned cells as *missing-not-at-random*, not as values. Cells flagged by D1 become NaN for XGBoost's learned default path, or get a one-sided truncated kNN fill that accepts only donor values beyond the bound. This follows the limit-of-detection imputation literature (QRILC/GSimp, [Wei et al. 2018](https://ideas.repec.org/a/plo/pcbi00/1005973.html)). It turns "clipped toward the middle" into "unknown but extreme", which keeps the lay cue. A cheap complement is a clip-surviving orientation encoding: the argmax axis and sign of the gravity mean as categorical inputs. Clipping toward the median never flips a sign, so this keeps the posture cue under F5. It is untested, and it should be checked that per-column clip bounds do not reorder the gravity triplet. Monotone compressive-warp augmentation (tanh toward the median) is the protocol-legal alternative to clip augmentation, but it is weaker evidence. F8's "nonlinearity" kind, where C_ens already scores 89.4, is now opened, so it can no longer serve as clean evidence for such a warp ([lg_f8.md](../research/t4_robust/results/lg_f8.md)).

**For missing groups, the protocol itself picks the method.** The strongest external evidence favours training with structured group dropout plus an availability mask. On HHAR, structured sensor dropout raised retention under 50 % channel loss from 77.0 to 81.1 % ([HeteroWear 2026](https://arxiv.org/pdf/2611.19027)). Removing structured-failure training cost 3.5 F1 on imperfect data, against 0.96 on clean ([MCSTN 2026](https://arxiv.org/pdf/2605.00913)). But the `drop` primitive *is* F4. Under LOFO, F4 is scored by a model retrained without it, so NaN-augmentation cannot earn F4 credit. S1 confirmed this (F4 −0.02) ([lg_steps.md](../research/t4_robust/results/lg_steps.md)). The protocol-compatible route is **reduced-feature models**, which need no corruption at training time. Saar-Tsechansky and Provost found they "consistently outperform" predictive imputation, with the advantage growing as feature imputability drops ([JMLR 2007](https://jmlr.org/papers/v8/saar-tsechansky07a.html)). The repo has a partial result: the E6 SVM group-subspace ensemble raised unseen F4 by **+9.7** at clean −0.14, but failed latency at 13.7 ms ([screen_table.md](../research/t4_robust/results/screen_table.md)). An XGBoost version needs only one member per row. It stores one model per dropped coarse group, plus the pair that matters for posture (tGravityAcc and angles). The row's NaN pattern picks the model, and the current kNN path is the fallback for rare patterns. That should fit the latency budget.

This also restores posture redundancy without new columns. The gravity mean (40–42) and gravity energy (56–58) sit in the tGravityAcc group, while angle(·, g) (558–560) sits in the angle group, so each can back up the other. Whether F4 treats them as separate groups must be checked in `corrupt.py`. If F4 removes both in one row, no kept-column method can restore sit/stand. That is a limit to report, not a bug.

**Calibration at levels 3–4 has the least leverage.** F1 mixes three effects:

| F1 component | Per-row remedy | Evidence |
|---|---|---|
| Physical per-sensor gain | Cancelled exactly by log-ratio, level-free features under the repo's gain model | S3 gained only F1 +0.18 at zero clean cost |
| Single-axis gravity bias | Not cancelled by any within-row normalisation. A gravity-norm consistency residual can *detect* it | Untested |
| Independent per-column offsets | None: each column moves independently. Only robust down-weighting and the existing calibration copy (E2) help | |

Real devices make this matter: zero-g offsets span **−8.5 % to +7.5 % of g** across 36 phones ([Stisen et al. 2015](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)). Stisen's clustering fix needs device-level pooled statistics, which the per-row rule forbids. The realistic goal for F1 is to *not lose* ground while fixing F2 and F5. That is exactly why the gate must not send F1 rows to the calibration-weak specialist.

**Weak spot 5, the loss of block 65–265, is partly a misdiagnosis.** The lost time-domain magnitudes are rotation-invariant, but tGravityAccMag is about 1 g in every posture and so carries no sit/stand/lay information. The motion-level information in tBodyAccMag survives in spectral form in the kept f*Mag blocks (502–553). Three things are worth building from kept columns, all appended rather than replacing:

- **A gravity-weighted "vertical energy" proxy,** Σᵢ ĝᵢ²·Eᵢ. It is invariant to signed permutations, because ĝᵢ² and Eᵢ permute together, and it approximates the along/perpendicular-to-gravity split that cost only 12.2 points in Yurtman 2018.
- **Axis-summed spectral energies.**
- **Learned Parseval maps** from fBodyAcc band energies to tBodyAcc energy. These give a backup in a *different* corruption group from the one they back up.

Expect zero clean gain. The earlier ridge rebuild also added nothing clean. Their only value is on F2 and F4.

## Ranked candidates and their expected price

The clean costs below are my estimates, extrapolated from in-repo runs. They are not measurements.

| Rank | Method | Weak spots hit | Evidence | Expected clean cost | Main risk |
|---|---|---|---|---|---|
| 1 | **Gated specialist**: geometry-plausibility margin plus D1 saturation detector routes rows to LG_s (sorted, invariant, spectral) | F2, F5 (also the single flips) | S2 unseen F2 95.0; spectral member 97 % on saturation; dynamic-selection and Learn++.MF logic | 0.1–0.3 pts (gate FPR 1–3 % × ~3-pt specialist gap on hard rows) | Gate firing under F1/F3 (specialist −13 / −10 there); detector latency |
| 2 | **Orientation repair**: best of 48 signed permutations by kNN plausibility, fed to the unchanged C_ens | F2 | None external; cheap to test on stored models | ≈0 by construction (identity wins on intact rows) | Static stand↔lay ambiguity |
| 3 | **Censored-as-missing for saturation** (D1-flagged cells → XGB NaN path or one-sided truncated kNN) plus clip-robust gravity-sign/argmax categorical inputs | F5 | MNAR/limit-of-detection imputation; mechanism analysis | ≈0 if D1 is specific | D1 false positives (clean rows with few extremes) |
| 4 | **Reduced XGB models per missing coarse group** (plus the tGravity+angle pair), selected by the row's NaN pattern, kNN fallback | F4 | Saar-Tsechansky 2007; E6 F4 +9.7 at clean −0.14 | ≈0 (only used when groups are missing) | Storage; F4 group definitions |
| 5 | **Appended invariant / level-free block** (S3 log-ratios, Σĝ²E, axis-summed energies, Parseval backups) in the XGB member | F1 gain, F2, F4 (small) | S3: clean +0.01, p5 +4.0 | 0–0.2 pts | Gains too small to pass ADOPT alone |
| 6 | Shared canonical permutation (gravity-led, soft tie frame) as the specialist's input instead of independent sorting | F2 | Canonicalisation/frame averaging (Ma 2024); S2 cross-block loss | Specialist only | Gravity estimate corrupted by F1/F5 |
| 7 | Per-member temperature calibration before fusion; median fusion once there are ≥3 members | All (via fusion) | Ovadia 2019; TMLR 2025 | ≈0 | Clean-fitted temperatures can worsen under shift |
| ✗ | Orbit-trained main model, 48-TTA on the current model, MEMO, stacking on development families, D2 as an adoption criterion, pooled/device normalisation | | E1/S2 failures; no SVM/XGB parameters to adapt; per-row rule | | |

## A pre-registerable plan in the existing T4 format

The plan goes in as **Addendum 16** (Addendum 15 is the translator study), written before any run and with its SHA-256 logged. Unchanged from the existing protocol: leave-one-device-out (A→B, B→A), 3 aug seeds, fresh corruption seeds, LOFO units for any recipe that contains a family's primitive, the leak-block check on 65–265 (flat, noise and NaN), and the label-permutation run.

**Step W0 seals a new family before anything is scored.** F6–F9 are all opened. F10 should differ structurally from both the development families and the candidate fixes. One option has three kinds:

- **Single-axis band-limited attenuation:** high bands of one axis × (1 − s).
- **Sensor-frame mismatch:** a signed permutation applied to accelerometer columns only, with gyroscope untouched. This deliberately probes the gravity-led canonicalisation pitfall.
- **Two-family composites at half severity:** saturation + flip, and group-missing + gain. These test gate interactions.

F10 is coded, smoke-tested (finite, cols 65–265 untouched, no model scored) and hashed before W1.

**W1 is report-only.** It measures detector behaviour with thresholds fixed at 1 % FPR on inner-CV clean training-device rows: firing rate on clean test-device rows, firing rate per F1–F5 level, and single-row latency. No decision is made here, and thresholds are never revised after seeing family rates.

**W2–W6 each have one primary configuration, scored against C_ens ens.** Variants are reported and never selectable.

| ID | Primary | Sensitivity variants (not selectable) |
|---|---|---|
| W2 | Rank 1: hard switch to LG_s when either detector fires | Soft mean of C_ens and LG_s when fired; D3 detector; canonical-permutation specialist |
| W3 | Rank 2: orientation repair on stored C_ens | Repair restricted to rows the detector marks |
| W4 | Rank 3: D1 → NaN/truncated kNN plus gravity sign/argmax inputs | |
| W5 | Rank 4: reduced-XGB hybrid | |
| W6 | Rank 5: appended invariant block | |

**The decision rule keeps the existing clauses and adds one.** Clauses (a)–(e) stay as they are: clean ≥ ref − 0.3 or McNemar p ≥ 0.05; LOFO mean ≥ ref + 1.0; no family below ref − 1.0; sit and stand ≥ ref − 1.0; idle single-row median latency ≤ 10 ms. Two additions:

- **A new worst-case clause:** p5 ≥ ref, with CVaR-10 % reported with bootstrap CIs over corruption and aug seeds. It is needed because "stand out on robustness" is a tail claim, and the current rule rewards only the mean.
- **Per-family reporting:** U_f for each family, plus a split of F2 into flip and swap levels. A method that hard-codes the hyperoctahedral group is *structure-aware* on F2, so its F2 gain is labelled as in-design, not as generalisation evidence.

**Combination and confirmation follow the existing union rule.** Take the union of the ADOPT primaries, screen it once, then confirm on fresh seeds. **F10 is opened once** for C_ens, MIX2 and the final candidate. The candidate is adopted as the improved C_ens only if F10 ≥ C_ens F10 − 0.3. It is recommended over MIX2 only if it also passes MIX2's addendum-14 gate and F10 ≥ MIX2 F10 − 0.3. The run order is chosen for cost: W3 and W1 need no retraining, W2 reuses LG_s, and W4–W6 retrain only the XGB member, before any SVM retraining.

## Conclusion

The weak-spot pattern says something larger than "add more augmentation". C_ens is strong exactly where its inputs are trustworthy, and it collapses when about 25 signed gravity columns are rewritten or censored. The project's own history shows that forcing invariance on the whole model shifts the loss onto noise, calibration and sit/stand. The design question is therefore *when* to be invariant, not *whether*. A per-row gate is the answer that the per-row rule, the 10 ms budget and the LOFO protocol all allow. The remaining limits are real. Per-column calibration offsets cannot be undone from one row. A row missing both the gravity and the angle groups has no posture information left. A permuted static row can be a perfectly plausible different posture.

One implication runs against intuition. The decisive experiment is not a new model but a detector-firing table: the per-family firing rate of a gate tuned only on clean rows. If the gate stays quiet under calibration and noise and fires reliably under swaps and clipping, C_ens can borrow the specialist's 95 % geometry and 97 % saturation figures almost for free. If it does not, no amount of member engineering will make the trade come out positive. The sealed F10 result, not F2 or F5, is then the only number worth quoting.
