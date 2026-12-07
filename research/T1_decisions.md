# T1 decision memo (Step 3): hand-off to T2 / T3 / T4

**Assumption:** each test CSV is processed on its own. `infer.py` uses no statistics pooled across test files.

**Source tags:**
- [V]: re-run by the coordinator.
- [F]: `t1_findings.md`.
- [G]: `t1_gap_novelty_gain.md` / `t1_gap_sitstand_related.md`.
- [E]: teammates' EDA on `origin/main` (`eda/results/*.json`, `tools/build_*_nb.py`).
- [Q]: a quick check I ran while writing this memo (script `/tmp/claude-1000/s/843207323747/scratchpad/memo/leak.py`, same CSVs). It has **not** been re-run by anyone else, so T3 must reproduce it.
- [U]: unverified.

## 0. What changed: the teammates' EDA found a label leak we missed

The teammates found that features **65-265 carry additive noise on both devices, and the per-row noise std tracks the class id** [E]. A logistic regression on that one number gets 97.3% / 98.0% in-device and **98.0% A→B** [E]. I confirmed it [Q]:

| | walk | up | down | sit | stand | lay |
|---|---|---|---|---|---|---|
| mean row std over cols 136-265, Device A | 0.44 | 1.18 | 2.07 | 3.04 | 3.97 | 4.89 |
| mean row std over cols 136-265, Device B | 0.44 | 1.18 | 2.08 | 3.03 | 3.97 | 4.93 |

Consequences:
- Our "scale sub-structure" in 1d (cols 65-135 std ≈ 3.1) is this noise block.
- Our two best numbers probably come partly from the leak:

| Features [Q] | LR A→B / B→A | RBF-SVM C=10 A→B / B→A |
|---|---|---|
| block 15-135 median-centred (all 561 cols) | 94.34 / 93.56 [V] | 98.81 / 98.95 [V] |
| block 15-135 median/std (all 561 cols) | 97.50 / 97.50 [V] | 99.28 / 99.14 |
| **cols 15-64 median-centred, cols 65-265 dropped** | **96.95 / 96.53** | **96.64 / 96.98** |

With the noise block removed, the **RBF advantage disappears** (it reads the noise *magnitude*, which a linear model cannot). **Inference [U]:** the 3-point gain of median/std is probably also leak-driven. Dividing by a row std dominated by cols 65-135 injects 1/(noise scale) ≈ class information into cols 15-64.

Device-classifier tests cannot find this leak, because the noise is **the same on both devices**. Adversarial validation finds device differences, not shortcuts that both devices share.

## 1. Preprocessing recommendation (T2)

All steps are per row or fitted on training data only.

1. **Drop cols 65-265 (the noise block) in the default model.** Whether the hidden device keeps "noise ∝ class" is unknown [U]. A model that relies on it is a bet on the test generator, not on human movement. A leak-using variant may be kept only as a clearly labelled ablation, and only if the team decides so explicitly. It must never be the silent default.
2. **Per-row block standardization of the offset block's clean part, cols 15-64:** z = (x − row median)/row scale.
   - Centering alone cancels any shared offset (proven, exact). Standardizing also cancels a shared positive gain (exact for a·x + b·1, a > 0) [F 1f: block-gain scenario, 0.974 vs centering's worst 0.64].
   - Row scale: IQR or std over 15-64 only. It is **untested on 15-64**, so T2 compares centring vs median/IQR vs median/std there.
   - Never hard-code the +12.5 (the teammates' notebooks use an oracle `-= 12.5` [E]; that is fine for EDA, not for `infer.py`).
3. **Shift augmentation** during training (A+B):
   - 1-3 random contiguous blocks per row, anywhere in the kept columns.
   - Offset U(−3, 3)·std and gain U(0.8, 1.25) (the [F 1f] setting).
   - Expected cost: 0.3-3.3 points clean, in exchange for much better mean and worst case under unseen-block shifts [F 1f].
   - All 1f numbers include the noise block, so they must be re-run without it.
4. **Robust scaling + clipping:** RobustScaler (median/IQR, fitted on train) then clip to e.g. ±10 (bound to be tuned).
   - Rationale: heavy tails. The teammates count 1890 / 3604 (A) and 1808 / 3605 (B) rows with some |robust z| > 10 [E]. TASKS.md says ~80%. The definitions differ [U], so reconcile them.
   - Clipping caps the damage any single shifted feature can do. Its benefit is untested [U].
5. **Protect sit/stand features:** cols 40-64 (tGravityAcc, inside the offset block) and 554-560 (angle features) [G 2c]. Note that the 65-265 drop also removes cols 65-79, which hold more tGravityAcc features [G 2c layout; their noise is from E].

## 2. Stress-test protocol (T3, `src/validate.py`)

**General rules:**
- Directions: A→B and B→A.
- Synthetic-device seeds are disjoint from the augmentation seeds. Block-length ranges and magnitude grids differ from the augmentation's.
- At least 20 seeds per cell; each seed applies one fixed transform to all rows.
- Report **clean, mean and worst case** per scenario.

| Family | Settings |
|---|---|
| **R: realistic sensor errors** [G 2b] | Linear-feature gain log-U[0.96, 1.04] (typical) and [0.90, 1.10] (severe). Energy-type features get g² ([0.92, 1.08] and [0.81, 1.21]). Gravity-mean offset from ±0.05 g (typical) to ±0.15 g (severe), converted to feature units. The column-to-feature-type map is only partly verified (cols 0, 40, 41, 558-560 [G]); treat R as approximate. |
| **S: synthetic block shifts** [G 2b] | Shared offset k·(block median std), k ∈ {0.5, 1, 2, 4, 8, 16, 32} (the real A-B shift is about 4-35 std [G]). Shared gain a ∈ {0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0}. Combined a·x + b. Random block positions plus the fixed 15-64 block. |
| **C: controls where the guarantee ends** | Per-column offsets b_j ~ N(b, (0.25b)²). Mixed g/g² gains within one block. Additive Gaussian noise. **Leak-break:** permute the 65-265 noise across rows; this is only relevant if any model keeps those columns. |

**Accuracy reporting:** report all of the above, plus McNemar between the final 2-3 candidates on each LODO direction.

**Inference time:** median and p95 µs/sample, measured as in `infer.py`.

## 3. Model shortlist (T3)

All candidates use the §1 preprocessing and are scored by `lodo_score` plus §2.

| # | Candidate | Evidence so far | To do |
|---|---|---|---|
| 1 | **Fast baseline:** per-row standardization of 15-64, drop 65-265, StandardScaler + LR | 96.95 / 96.53 with centring [Q]; folded LR ≈ 58 µs vs 154 µs sklearn (deep-research check, all 561 cols) | tune C; centring vs IQR vs std |
| 2 | **LightGBM** on the same features | LODO 0.985-0.987 at 75-200 features, with oracle offset fix and noise block dropped [E] | re-run with per-row standardization (not the oracle) + augmentation + §2 |
| 3 | **RBF-SVM** on the same features | 96.64 / 96.98 without leak [Q]; 98.8-99.0 only with the leak [V]; without augmentation it collapses to about 32% at k = 3 [G 2c] | tune C/γ; augmentation is mandatory |
| 4 | **LR + non-linear sit/stand specialist** (RBF or LightGBM, applied only to rows predicted sit/stand) | 96.09 / 96.59 with the leak present [G 2c]; leak-free number unknown | re-run without 65-265 |
| 5 | Soft-vote of 1 + 2 (calibrated) | none | keep only if it wins LODO **and** §2 |

**Not to do:**
- a hard-coded offset;
- test-set / pooled statistics in the default path;
- IRM / DANN / CORAL / TENT / SHOT (2 environments; DomainBed: no method beats ERM by more than 1 point) [G 2d];
- ECOC / OvO / class weighting for sit/stand (it does not move the sit/stand errors) [G 2c];
- deep models on 7.2 k rows of handcrafted features (Bento 2022: handcrafted + LR has the best OOD average) [G 2d];
- selecting on random K-fold;
- silently exploiting the noise leak.

## 4. Notes for T4 (`infer.py`)

- **Per-sample path:** load the CSV, then do everything in numpy:
  1. drop 65-265;
  2. row median/scale on 15-64;
  3. RobustScaler + clip;
  4. model.
- Each step is a fixed function of the row plus training constants.
- Sort files numerically. Start the timer after the CSV load and stop it after the prediction. Load the model once and make a warm-up call.
- **Fast path:** fold scaler + LR into one affine map, `argmax(x @ W + b)`. Unit-test that it matches the sklearn pipeline on all training rows.
- **Benchmark before the final choice:**
  - SVM single-row latency (≈ 2 ms with ~1970 SVs in sklearn [V], one noisy run);
  - LightGBM single-row latency (not measured [U]);
  - ONNX / numpy-RBF alternatives.
- **Optional `--pooled-stats` flag** (transductive per-feature location, shrunk toward the training median), **off by default** until the TA allows it. NOTE showed that naive test-batch statistics are worse than no adaptation on HAR streams [G 2d].
- **Guards:** NaN / ±inf handling, a header check, and a 561-column assert.

## 5. Teammates' EDA vs ours

| Topic | Teammates [E] | Ours | Verdict |
|---|---|---|---|
| Offset | +12.5 on A, cols 15-135, no gain | −12.50 B−A, gain median 0.997 [F] | agree |
| Device AUC | 0.99998 → 0.5006 (LightGBM, oracle fix, noise dropped) | 1.0 → 0.49 (LR/HGB, per-row centring, null max 0.516) [F] | agree |
| Noise block 65-265, std ∝ class | found; 98.0% A→B from one number | missed; confirmed [Q] | **they are right**; our headline numbers need re-doing |
| Offset fix | oracle −12.5 | per-row (no constants) | use per-row in production |
| Cross-device LR | 94.31 / 93.06 (oracle, all cols); 96.84 / 96.75 (oracle, noise dropped) | 94.34 / 93.56 (per-row) [V]; 96.95 / 96.53 [Q] | consistent |
| Validation | LODO; selection on LODO | LODO + stress test | agree; add §2 |
| Feature selection | LightGBM-gain top 150/200 | not done | T2 should re-check under per-row standardization + §2 |
| Heavy tails | ≈ 50-52% of rows with \|rz\| > 10 | TASKS.md says ~80% | definitions differ [U] |

## 6. Open questions / unverified

1. Does the hidden test set keep the 65-265 noise ∝ class? This is the key team decision, and the question goes to the TA together with TASKS.md Q1-Q5.
2. Why median/std was +3 points; the leak hypothesis is untested [U].
3. Leak-free numbers for the specialist, LightGBM with per-row standardization, and augmentation [U].
4. All of [F 1f] and [G 2c]'s stress tables were run with the noise block in; they must be re-run.
5. Whether subjects overlap between A and B [G 2c: unknown].
6. Stisen 2015 accuracy-drop numbers have not been read [G 2d].
7. The deep-research "92.5% mean / 91.4% worst" is superseded by [F 1f]; do not quote it.

## 7. Stand-out checklist

| Item | Owner |
|---|---|
| Proposition: per-row centring cancels a shared offset; standardization cancels shared a·x + b (a > 0). Cite LayerNorm (Ba 2016), GroupNorm, SNV (Barnes 1989), z-normalization. **The property is known; the application (shift-block diagnosis → per-row block normalization for single-sample tabular cross-device HAR) is ours.** Also state its limits (per-column offsets, mixed g/g², noise). | T1 |
| Per-feature A−B shift plot ([F 1g] `t1_smd_per_feature.png` / [E] `04_shift_by_index.png`), device AUC before/after with permutation null, **plus the noise-leak figure** ([E] `03b_noise_vs_class.png`) | T2 |
| Robustness table (methods × §2 scenarios, clean / mean / worst, both directions) + McNemar on the top 2-3 | T3 |
| Model card (per-device accuracy, stress curve, known leak, limits), leakage checklist (no test stats, no oracle constants, noise-block decision documented), HF Spaces demo | T4 |
