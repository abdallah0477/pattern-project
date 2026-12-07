# Oral discussion prep: Q&A and a 5-minute walk-through

Numbers come from `t1_findings.md` [F], the gap files [G], the coordinator-verified list [V], the teammates' EDA on `origin/main` [E], and the quick check in `T1_decisions.md` §0 [Q, to be reproduced by T3]. Before the oral, swap in T3's final numbers where marked **(final: T3)**.

## Likely questions

**1. What is the device shift?**
- Features 15-135 (121 contiguous columns) are about 12.5 higher on Device A than on Device B. The offset is uniform: column offsets have mean −12.50 and sd 0.05 [F 1d].
- It is the same for every class (per-class offsets −12.49 to −12.51) [F 1d].
- It is a pure offset: fitted gain median 0.997, within A-vs-A sampling noise [F 1c].
- A model trained on A therefore scores 16.6% on B, which is chance [F, TASKS].

**2. How do you know it is an offset and not a gain?**
- We fit B ≈ a·A + b on class-matched quantiles. The gain a has median 0.997 (IQR 0.981-1.007), and fitting a gain improves the RMSE by only a factor of 1.012 [F 1c].
- The teammates reached the same conclusion with a different method (class means) [E].

**3. Why not just drop columns 15-135?**
- It works for A vs B: 94.3% A→B [F, TASKS].
- But it throws away real information. Columns 40-64 are gravity features that separate sitting from standing [G 2c].
- It also only helps if the next device shifts *the same* block. Per-row normalization is the same operator for any block and needs no knowledge of the shift size.
- (Now we drop 65-265 for a different reason: see Q12.)

**4. Why not subtract 12.5?**
- It is an oracle constant for Device A. A new device can have a different offset.
- Subtracting the row's own block median cancels *any* shared offset from a single sample, with no constants.

**5. Why per-row normalization, and not statistics over the test set?**
- Each test file holds one sample and is timed on its own. Whether pooling test files is allowed is unconfirmed (TA question).
- Test-batch statistics can also hurt. In NOTE, naive test-batch BN was worse than no adaptation on HAR streams (HARTH error 68.6% vs 62.6%) [G 2d].
- We keep pooled statistics only as an opt-in flag, off by default.

**6. Is the invariance proposition your invention?**
- No. The property is known:
  - LayerNorm (Ba et al. 2016) states invariance to per-case re-centring and re-scaling;
  - GroupNorm applies the same operator to channel groups;
  - SNV (Barnes 1989) is row-wise standardization of spectra.
- Our part is the *application*: diagnosing a shifted block in tabular HAR features, then normalizing that block per row, for single-sample cross-device inference [G 2a].

**7. What if the new device changes gain, not offset?**
- If the gain is shared across the block (a·x + b, a > 0), per-row *standardization* cancels it exactly. Centering alone does not: on a block-wide gain, centering's worst case fell to 0.64, while standardization stayed at 0.97 [F 1f].
- Real sensor gains are only ±2-4% (datasheets) [G 2b]. On derived features they become per-column effects (g on linear features, g² on energy features), which no per-row operator cancels exactly. Augmentation covers that part approximately.

**8. Is the shift physically realistic?**
- No. The shift is 4-35 feature stds [G 2b].
- Real accelerometer offsets are tens of mg (median 10-19 mg, 95th percentile 44-71 mg across 116 phones, Kos 2016) [G 2b]. Their effect lands mainly on gravity-mean features, at a small fraction of their range.
- So the shift was almost certainly injected by the course staff [inference]. That is why we also test large synthetic shifts.

**9. Why is random K-fold CV misleading?**
- Within Device A, CV gives 93.6%; the same model on Device B gives 16.6% [TASKS].
- Random folds mix rows from the same device, so they measure in-distribution accuracy and hide the shift.
- We validate with leave-one-device-out (A→B, B→A) plus synthetic-device stress tests.

**10. How do you know there are no other hidden device shifts?**
- After per-row centering, a device classifier scores ROC-AUC 0.49 (LR) and 0.49 (HGB). That is inside a label-permutation null (max 0.516) [F 1a].
- No feature has device AUC > 0.6, and every |SMD| ≤ 0.065, at the level of A-vs-A sampling noise [F 1b].
- The teammates got 0.5006 with LightGBM [E].
- **Limit:** this only finds differences *between* devices. It cannot find something both devices share, which is exactly how the noise leak (Q12) hid from it.

**11. Is the 97.5% trustworthy?**
- Only partly. It is a real LODO number [V], but it was computed with columns 65-265, which carry the class-dependent noise (Q12).
- With that block dropped, centred LR gives about 96.95 / 96.53 [Q].
- We report the leak-free number as our main result **(final: T3)**.

**12. What is the "noise block"?**
- The teammates found that columns 65-265 have added noise on both devices, with a per-row std ≈ 0.44, 1.18, 2.07, 3.04, 3.97, 4.89 for classes 0-5 [E, Q].
- That one number classifies at 98% A→B [E]. It is an artefact of how the data was generated, not human movement.
- We do not rely on it, because the hidden device may not keep it. It also explains why the RBF-SVM looked better (98.8%): without the block, its advantage disappears (96.6 / 97.0 vs LR 96.95 / 96.53) [Q].

**13. Why is sitting vs standing hard?**
- Both are static postures with almost no body motion. They differ only in trunk tilt relative to gravity.
- In the original UCI-HAR, sitting had the lowest recall (88%) [G 2c]. In our data it accounts for 76-82% of LR errors [F 1e].
- The useful features are the gravity means (cols 40-79, partly inside the shifted block, so the shift handling matters) and the angle features (554-560) [G 2c].

**14. What did you try for sit/stand?**
- A static/dynamic hierarchy gave +0.1-0.25 points.
- OvO and ECOC gave < 0.7 points and left the sit/stand errors unchanged.
- A non-linear sit/stand specialist on top of LR reached 96.1 / 96.6 [G 2c], but that run still contained the noise block (to be re-run).
- **(final: T3)**

**15. Why LR / SVM / LightGBM and not deep learning?**
- We have 7.2k rows of precomputed handcrafted features, not raw signals.
- On such features, linear and kernel models are at the top on UCI-style HAR [G/deep research]. Out of distribution, handcrafted + LR had the best average macro-F1 (70.0 vs CNN 65.3) in Bento et al. 2022 [G 2d].
- Runtime also counts in the ranking.

**16. Why not a domain-generalization algorithm (IRM, DANN, CORAL)?**
- We have 2 environments and at least 121 shifted features. IRM provably needs more environments than spurious dimensions (Rosenfeld 2021) [G 2d].
- In DomainBed, no method beats ERM by more than 1 point on average [G 2d].
- A closed-form per-row transform already removes the A/B shift exactly.

**17. How is time measured?**
- Per sample. The timer starts after the CSV is loaded and stops after the prediction, and the time is written to `time.txt` with 3 decimals.
- The model is loaded once and gets a warm-up call. The hot path uses numpy only.
- Folded LR took about 58 µs vs 154 µs for the sklearn pipeline (deep-research check). The RBF-SVM took about 2 ms per sample in sklearn [V].
- **(final: T4 benchmark)**

**18. What does augmentation cost and buy?**
- Without augmentation, every method collapses when *other* blocks are shifted: worst case 0.17-0.31 [F 1f].
- With random per-block offset/gain augmentation, the mean and worst case rise a lot (e.g. A→C "full", centred: 0.548 / 0.166 → 0.848 / 0.440), at a cost of 0.3-3.3 points clean [F 1f].

**19. Isn't your stress test just testing your augmentation?**
- That risk is why the test is disjoint from the augmentation: different seeds, block lengths and magnitude ranges, plus gains and noise.
- We also add out-of-guarantee controls (per-column offsets, mixed gains). And we report worst case, not just the mean.

**20. What would break your method?**
- Per-column (non-shared) offsets or gains on many columns at once.
- A shift on columns the model relies on most, beyond the augmentation range.
- Label-dependent artefacts in the test set that differ from training.
- We show these honestly in the robustness table **(final: T3)**.

**21. Is there leakage in your pipeline?**
- All scalers are fitted on training rows only, and per-row transforms use only the row itself.
- There is no oracle constant, and no test statistic is used by default.
- The noise-block decision is documented. The leakage checklist is in the model card (T4).

## 5-minute walk-through (anyone can give this)

1. **(0:00) Task.** Classify 6 activities from 561 precomputed smartphone features. Training data comes from two phones; the hidden test is a new phone, one sample per file, timed.
2. **(0:30) The surprise.** Within one phone, LR gets 93.6%. Train on A and test on B and it gets 16.6%, which is chance. Random CV would never show this, so we validate leave-one-device-out.
3. **(1:00) Diagnosis.** We trained a classifier to tell the phones apart, and it was perfect (AUC 1.0). The per-feature A−B plot shows one plateau: columns 15-135 are 12.5 higher on A, with the same offset for every class and every column, and no gain. That is 4-35 feature stds, far beyond real sensor errors (tens of mg), so it was most likely injected.
4. **(1:45) Fix.** For each sample, subtract the row's own median over the block, or standardize the block by its own median and scale. A shared offset (and, with standardization, a shared gain) cancels exactly. The property is known from LayerNorm/GroupNorm/SNV; applying it here is our contribution. After the fix, the device classifier is at chance (AUC 0.49) and cross-device accuracy jumps from 16.6% to about 94% with plain LR.
5. **(2:45) The second trap.** Columns 65-265 carry noise whose size grows with the class id, so one number predicts the class at 98%. Device tests could not see it, because both phones share it. We drop that block (team decision, see T1_decisions §1), so our model learns movement, not an artefact. Leak-free LR is about 96.5-97% **(final: T3)**.
6. **(3:30) Unseen phones.** A new phone may shift *other* blocks. With synthetic "device C" tests, disjoint from training, every unaugmented model collapses. Training with random block offset/gain augmentation keeps the mean and worst case much higher, for a small clean-accuracy cost. We report clean, mean and worst case in one table, with McNemar tests between the top models **(final: T3)**.
7. **(4:15) Remaining errors and deployment.** Most remaining errors are sitting vs standing (posture differs only by tilt). The best fix there is non-linear models or a sit/stand specialist. Inference is a pure numpy per-sample pipeline: one model load, a warm-up call, and microseconds per sample for LR. We use no test-set statistics.
8. **(4:45) Takeaway.** Find the shift, remove it exactly per sample, refuse shortcuts, and prove robustness with a worst-case table, not one accuracy number.
