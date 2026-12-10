# T3 ensembles around the RBF-SVM, and XGBoost: summary

Entry point for this study (`research/t3_ensemble/`). Notebooks: [`01_svm_ensembles`](../notebooks/01_svm_ensembles.ipynb),
[`02_xgboost`](../notebooks/02_xgboost.ipynb), [`03_comparison`](../notebooks/03_comparison.ipynb); figures in
[`../figures/`](../figures/); saved models in [`/models`](../../../models/README.md); leakage check in
[`leak_check.md`](leak_check.md). Full leaderboards (generated) are at the bottom of this file.

## Bottom line (confirmed: 3 outer seeds × 10 stress seeds, both directions; mean ± sd over seeds)

| config | clean A→B / B→A | clean avg | McNemar vs SVM (b/c, p) per seed | stress mean | p5 | held-out | latency | verdicts vs SVM |
|---|---|---|---|---|---|---|---|---|
| **SVM_REF** (C 2³, γ 2⁻⁸, clip ±2, mix0.5) | 97.86 / 97.95 | 97.91 ± 0.04 | — | 95.03 | 86.80 ± 0.17 | 93.52 | 0.46 ms | reference |
| HGB final | 97.84 / 98.10 | 97.97 ± 0.08 | 76/68 .56; 65/59 .65; 69/69 1.0 | 95.23 | 84.78 | 94.05 | 4.96 ms | WORSE ×3 (p5 −2.0) |
| **XGB d4, lr 0.2, 500 trees** (best XGB) | 97.80 / 98.17 | 97.98 ± 0.06 | 72/63 .49; 72/67 .74; 75/72 .87 | 95.19 | 84.29 ± 0.27 | 94.03 | 0.53 ms | WORSE ×3 (p5 −2.5) |
| soft_platt[SVM+HGB] | 98.08 / 98.20 | 98.14 ± 0.08 | 37/21 .048; 32/12 .004; 36/22 .087 | 95.61 | 87.02 | 94.29 | 5.5 ms | EQUIV ×3 |
| **stack_lr[SVM+XGB]** (best clean/held-out per ms) | 98.09 / 98.22 | 98.16 ± 0.04 | 48/30 .054; 53/35 .069; 50/32 .060 | 95.90 | 87.24 | 94.74 | **0.89 ms** | EQUIV ×3 |
| stack_lr[SVM+HGB+XGB] (best clean/held-out) | 98.16 / 98.18 | 98.17 ± 0.01 | 50/29 .024; 53/38 .14; 54/33 .031 | **95.94** | 87.29 | **94.78** | ~6.1 ms | EQUIV ×3 |
| **soft_platt_Jrob[SVM+XGB+SVMnoise1.0]** | 97.99 / 97.97 | 97.98 ± 0.04 | 35/25 .25; 20/20 1.0; 22/15 .32 | 95.55 | **87.94 ± 0.28** | 94.28 | **1.83 ms** | **ADOPT ×3** |
| **soft_platt_Jrob[SVM+HGB+XGB+SVMnoise1.0]** | 98.02 / 98.03 | 98.03 ± 0.04 | 36/24 .16; 32/25 .43; 20/13 .30 | 95.59 | 87.90 ± 0.15 | 94.30 | 7.2 ms | **ADOPT ×3** |
| XGB d4, 250 trees, colsample_bytree 0.3 (X3; best XGB on inner J) | 97.78 / 98.17 | 97.97 ± 0.07 | 74/62 .35; 70/72 .93; 70/65 .73 | 95.25 | 85.12 ± 0.14 | 94.12 | 0.40 ms | WORSE ×3 (p5 −1.7) |
| soft_platt_Jrob[SVM+XGB(cst0.3)+SVMnoise1.0] | 97.94 / 98.12 | 98.03 ± 0.02 | 37/29 .39; 35/28 .45; 28/16 .10 | 95.60 | 87.84 ± 0.14 | 94.36 | 1.58 ms | ADOPT ×3 |
| stack_lr[SVM+XGB(cst0.3)] | 98.22 / 98.15 | 98.18 ± 0.00 | 50/29 .024; 51/34 .082; 56/34 .026 | 95.90 | 87.26 | 94.73 | 0.74 ms | EQUIV ×2, EQUIV\* |
| stack_lr[SVM+SVMγ2⁻⁷+SVMγ2⁻⁹+HGB+XGB] (highest clean) | 98.23 / 98.23 | **98.23 ± 0.02** | 49/25 .007; 55/33 .025; 49/24 .005 | **96.04** | 87.44 | **94.87** | 6.9 ms | EQUIV\* ×3 |

(XGB = `xgb_d4_n500`; SVMnoise1.0 = the same SVM trained with Gaussian noise 1.0 on both augmented copies; `Jrob` =
ensemble weights chosen on the inner objective 0.5·clean + 0.25·stress mean + 0.25·S5-noise-1.0.)

1. **Two ensembles pass the pre-registered ADOPT rule on all 3 seeds**, both built from SVM_REF + XGB + a noise-
   specialist SVM with weights tuned on the robustness-weighted inner objective: p5 +1.10 to +1.14 (threshold +1),
   stress mean +0.5, held-out noise +0.8, clean +0.07 to +0.12 (not significant). The cheaper one (no HGB) costs
   1.83 ms/row, 4× the SVM, still 2.7× faster than HGB alone.
   **Caveats**: the margin over the threshold is small (+0.1 pt); the specialist + Jrob family was picked after
   seeing the seed-0 screening (selection bias), and only seeds 1–2 are fresh (same two devices, new augmentation and
   model seeds); hundreds of configurations were screened on the same two folds; the inner-chosen weights are unstable
   across seeds/directions (e.g. SVM 0.1–0.4, XGB 0.2–0.5, specialist 0.3–0.4). Treat it as "a real but small
   robustness gain", not a large one.
2. **If clean accuracy matters most**: SVM + HGB (+ XGB) stacking/soft voting gives a real, repeatable clean gain
   (+0.2–0.3 pt, McNemar p < 0.05 on most seeds; best 98.17–98.20), stress mean +0.8–0.9, held-out +1.1–1.3, but
   p5 only +0.2–0.5 → EQUIV (several are EQUIV\*, i.e. significantly better clean, which the two-sided rule labels
   WORSE). No ensemble improves both clean (significantly) and p5 (≥ +1) at once. The cheapest good one is
   `stack_lr[SVM+XGB]`: 98.16 clean (McNemar p 0.054–0.069 on every seed), stress mean 95.90, held-out 94.74 at
   0.89 ms/row; HGB adds nothing on top of XGB (they agree on 99.2 % of rows).
3. **XGBoost vs SVM**: the best XGB (inner J picks depth 3–4, 500 trees) matches the SVM on clean (97.98 vs 97.91,
   McNemar p 0.5–0.9) and beats it on held-out noise (+0.5), is as fast (0.53 ms), but loses 2.5 pt of p5 (S5 noise
   1.0: ~84 vs ~87). Verdict: WORSE under the rule; it is an HGB-like model that is 10× faster than HGB.
4. **Nulls**: bagged SVMs (worse), two-SVM diversity ensembles (inner CV puts all weight on SVM_REF), LR as a member
   (adds nothing), rank averaging (worst combiner), margin gating (defers too few rows to matter), calibrating /
   stacking on clean OOF only (hurts robustness: the meta-learner must see stressed OOF rows), re-tuning the SVM
   alone (14 variants, none better under the rule).
5. **Update after X2–X5 (12:30–12:55)**: no verdict changed. X2 (lr 0.05/0.1/0.3 × up to 1,000 trees), X4
   (min_child_weight, gamma, lambda, alpha, max_bin) and X5 (dart, gblinear) all score below the finalist on inner J;
   only two X3 column-sampling variants edged it (inner J 96.27–96.28 vs 96.22 at screening). Confirmed on 3 seeds
   they tie with it (inner J 96.22 vs 96.13; clean 97.97 vs 97.98; p5 85.1 vs 84.3, still −1.7 vs the SVM → WORSE ×3),
   and substituting them into the ensembles changes nothing beyond noise (ADOPT ×3 again, 98.03 / p5 87.84 vs
   97.98 / 87.94). The pre-registered finalist `xgb_d4_n500` was kept for the deployable models (decision below).
   Also confirmed: stacking five members (SVM_REF + SVMs at γ 2⁻⁷ / 2⁻⁹ + HGB + XGB) gives the best clean accuracy of
   the study, 98.23 ± 0.02, significant on all 3 seeds (McNemar p ≤ 0.025), stress mean 96.04, held-out 94.87, but
   p5 +0.6 only → EQUIV\* (better clean, fails the p5 bar), at 6.9 ms/row.
6. **Deployable models** fitted on A + B are in `/models/final_*.joblib` (see the section below).
7. **Per class** (winner `soft_platt_Jrob[SVM+XGB+SVMnoise1.0]`, clean, both directions, 3 seeds): precision / recall
   Walk 99.17 / 99.36, Upstairs 99.66 / 98.75, Downstairs 98.80 / 99.64, **Sit 95.07 / 95.30, Stand 95.56 / 95.27**,
   Lay 100 / 100. Sit↔Stand remains ~all of the error (173 sit→stand + 184 stand→sit of 375 errors). SVM_REF: Sit
   94.37 / 95.38, Stand 95.77 / 94.58.

## Storage note
Pruned on 2026-12-10: `results/scores/` (3.7 GB prediction cache), `results/fitted/` and `data/cache_ens/` were deleted. Everything here, plus the leaderboards (`leaderboard.json`, `lb/`), notebooks (saved outputs) and figures, is still valid. Re-running `run_batch.py` rebuilds the caches.

## Protocol (no leakage)
- **Outer = leave-one-device-out** (A→B, B→A), the same folds, augmentation seeds (12345/12346 + 1000·i) and
  model seeds as `research/t3_models/svm_confirm.py`. All reported numbers are outer numbers on the unseen device:
  clean, 13 stress scenarios (`src/stress.py`), held-out noise H1–H3 (never used for training or selection).
- **Inner = stratified 5-fold over the ORIGINAL rows of the training device only.** Each inner fold augments only
  its inner-train originals (copies of one row never cross the split), fits `HARPreprocessor` on inner-train, fits
  every member, and scores the inner-validation rows clean and under the 13 stress scenarios (stress seed 50+fold,
  disjoint from the outer seeds). Every hyperparameter choice, Platt calibrator, ensemble weight, gate threshold and
  stacking meta-learner is fitted on these out-of-fold (OOF) scores only. Inner selection objective
  **J = 0.5·clean OOF acc + 0.5·mean stressed OOF acc** (`Jrob` variant: 0.5 clean + 0.25 stress + 0.25 S5-noise-1.0).
- Code: `ens_core.py` (protocol, members, score cache), `ens_combine.py` (combiners), `batches.py` / `ensembles.py`
  (registries), `run_batch.py`, `evaluate_ens.py`, `leak_check.py`, `latency.py`, `save_models.py`, `deploy.py`,
  `summary.py`, `build_notebooks.py`, `nbhelp.py`; queues `queue*.sh`; logs in `results/logs/`.
- Decision rule (pre-registered, `harness.py`): vs SVM_REF of the same seed: ADOPT if clean within 0.3 pt or McNemar
  p ≥ 0.05, stress mean ≥ ref and p5 ≥ ref + 1; EQUIV if clean OK, stress mean ≥ ref − 0.3, p5 ≥ ref − 1; else WORSE.
  Added guard: ADOPT only if held-out noise ≥ ref − 0.3. `EQUIV*`/`ADOPT*` = the two-sided clean check failed only
  because clean was significantly **better**.
- Reference reproduced exactly: SVM_REF 97.91 ± 0.04 / 95.03 / 86.80 / 93.52 = `svm_confirm.md`.
- Screening = outer seed 0, 3 stress seeds; confirmation = 3 outer seeds × 10 stress seeds.
- **Multiple-comparison caveat:** ~300 configurations were screened on the same two outer folds. Choices inside a
  family are made on inner J, but which families went to confirmation was decided after seeing screening results.

## Leakage self-check (`leak_check.py`, `results/leak_check.md`)
- Structural asserts passed for 100 inner splits (2 directions × 10 seeds × 5 folds): no original-row id or row
  content on both sides, augmented rows only from inner-train originals, no test-device row in any training set.
- Shuffled training labels → outer 15.2–17.4 %, inner OOF 16.0–18.3 % (chance: 16.7 % random guess, 19.5 % majority).
- Why grouping matters: 5-fold over augmented rows (copies on both sides) gives 98.95 % for SVM_REF vs 97.86 % with
  the grouped split; the true cross-device accuracy is 97.9 %, so the grouped inner CV is an honest proxy.
- Saved models refitted from scratch reproduce the study's cached predictions on 100 % of test rows.

## Latency (single raw row → transform_row → model(s) → combiner, 1 thread, median of 500; background jobs paused)
SVM 462 µs (FastSVC float32), XGB d4/500 532 µs (Booster.inplace_predict), XGB d4/250 405 µs, LR 314 µs (mostly the
~300 µs transform), HGB 4,965 µs. Ensembles: SVM+XGB 891 µs, SVM+XGB+SVMnoise1.0 1,828 µs (two preprocessors:
the specialist has its own augmentation → its own scaler), SVM+HGB 5,527 µs, SVM+HGB+XGB 6,136 µs,
SVM+HGB+XGB+SVMnoise1.0 7,206 µs.
Final A+B models (`DeployedModel.predict_row`, float64 SVM kernel, quiet machine, median of 1,000 rows): SVM 1,407 µs,
stack_lr[SVM+XGB] 2,160 µs, soft_platt_Jrob[SVM+XGB+SVMnoise1.0] 4,027 µs. They are ~2–3× the per-fold figures
because the A+B SVMs have twice the support vectors (10.6k vs 5.2k; the kernel row is linear in #SV) and this path
uses float64; a float32 FastSVC gives identical labels on 2,000 rows at ~0.7 ms for the SVM.

## Decisions made without the user (asleep)
- Calibration = per-class Platt sigmoid on sklearn's ovr-shaped SVM decision (what `CalibratedClassifierCV(method=
  'sigmoid', ensemble=False)` does), fitted on our grouped inner OOF instead of CalibratedClassifierCV's own CV
  (it cannot refit the preprocessor or augment per fold). Calibrators use clean + stressed OOF rows.
- XGB X1 (structure) was screened fully; X3/X4 (sampling, regularisation; 250 trees) ran after the confirmation;
  X2 (lr × trees up to 1000) and X5 (dart, gblinear) only if time allowed (see the XGB section for what finished).
- Laplacian-kernel SVM: **not confirmed (skipped)**. Each outer fit + score takes ~15 min (precomputed L1 kernel,
  no BLAS), so 3 seeds × 2 directions × (outer + 5 inner) ≈ 9 CPU-hours, and the screen gave no reason to spend it:
  EQUIV with lower clean (97.68 vs 97.89) and lower p5 (85.99 vs 86.93), and as an ensemble member it added nothing.
- XGB finalist kept at `xgb_d4_n500` (chosen from X1 before X3 finished) although two X3 colsample variants beat it on
  inner J at screening: on 3 seeds they tie on inner J (96.22 vs 96.13, < 1 sd of the seed-to-seed spread of
  ensemble J) and give the same ensemble results; swapping would be selection on noise. `xgb_d4_cst0.3_n250` is a
  valid cheaper substitute (250 trees, 0.40 ms; in the ADOPT ensemble 1.58 vs 1.83 ms).
- Per-fold models (seed 0) are saved for reproducibility; the deployable models are refitted on A+B with the
  combiner fitted on inner 5-fold OOF over the original A+B rows (stratified by class × device, so both devices are
  in every fold), augmentation seed 2468. Their expected accuracy is the study's leave-one-device-out estimate.


# Details by experiment

## SVM + HGB / LR ensembles (confirmed, 3 seeds × 10 stress seeds)
1. **SVM + HGB ensembles are consistently a little better than the SVM on everything, but none passes ADOPT.**
   Best rules: `stack_lr[SVM+HGB(+LR)]` 98.17–98.20 clean, stress mean 95.84–95.89 (+0.8), p5 87.24–87.31 (+0.45),
   held-out 94.59–94.66 (+1.1); `soft_platt_Jrob` / `soft_equal` / `gate` 98.16–98.18 clean with McNemar p 0.001–0.01
   on every seed (clean gain is real), p5 +0.2–0.4. ADOPT needs p5 ≥ +1 and no ensemble reaches it, so the verdict is
   EQUIV (or EQUIV* where the clean gain is significant and > 0.3 pt).
2. LR adds nothing: SVM+LR soft votes put ~all weight on the SVM; equal-weight or rank combos are WORSE.
3. Calibrating on clean OOF only (`_cleanOOF`) hurts robustness, esp. stacking (p5 85.5 vs 87.2): the meta-learner
   must see stressed OOF rows.
4. Rank averaging is the weakest combiner (it throws away confidence).

## XGBoost (screening: outer seed 0, 3 stress seeds; selection by inner J)
- **X1 growth / size** (lr 0.2; 100/250/500 trees from one fit): inner J prefers shallow trees and more of them:
  depth 3 (96.24), lossguide 7 leaves (96.22), depth 4 (96.22) at 500 trees; depth 8 and 31 leaves are worst among
  the 500-tree fits (95.87 / 96.02), and depth 2 needs >500 trees. Same lesson as the HGB study (3.3).
- Outer: the good XGBs reach clean 98.0–98.1 (SVM 97.89, n.s.), stress mean 95.1–95.2 (≈ SVM 95.02) and held-out
  94.1 (SVM 93.46, better), but **p5 84.0–84.6 vs SVM 86.9** → WORSE vs SVM under the rule; they behave like HGB
  (85.1). The p5 gap is S5 noise 1.0, where the clipped RBF-SVM is the most robust model.
- Cost: XGB multi-class softprob trains 6 trees per round; ~19 min per inner unit for the 10 X1 structures (4 threads
  each, 4 units in parallel). Depth 8 alone dominates the cost.

## SVM-centred diversity (screening, seed 0, 3 stress seeds; SVM_REF here = 97.89 / 95.02 / 86.93 / 93.46)
- **Re-tuning the SVM alone** (svmdiv, 14 variants): nothing beats SVM_REF on the rule. clip ±1.5 and C 2¹ γ 2⁻⁷·⁵
  clip 1.5 are EQUIV (97.93 / 97.75 clean, p5 86.97 / 87.26); γ 2⁻⁷ loses p5 (82.1), γ 2⁻¹⁰ loses clean;
  `base` and `mix0.3` augmentation raise clean (98.06 / 98.04, significant) but cut p5 by 1–4 pt.
- **Two-SVM ensembles are null**: the inner CV puts ~all the weight on SVM_REF (soft_platt ≡ SVM_REF); equal weights
  are slightly worse. Different γ / clip / augmentation SVMs agree too often to help.
- **Bagged SVMs are null-to-worse**: each 80% bag loses ~0.3 clean; 7-bag soft / hard vote 97.74–97.77 (< SVM_REF).
- **Re-tuning the SVM as an ensemble member**: with HGB, γ 2⁻⁷ (a worse standalone SVM) gives the best pair stack
  (98.24 clean, McNemar 47/22 p = 0.004, held-out 94.83) but lower p5 (87.10); inner J does not prefer it over γ 2⁻⁸.
- **Noise-robust members** (to attack p5, the ADOPT barrier; p5 is set by S5 noise 1.0, where every SVM tops out at
  ~87%): HGB mix1.0 alone p5 86.74; SVM trained with noise 1.0 on both copies p5 87.70 (+0.8) but clean −0.26
  (WORSE); in ensembles the best p5 is 87.6 (soft_equal[SVM+SVMmix1.0+HGB+HGBmix1.0], 98.07 clean) = +0.7. **No
  combination reached +1 p5.** Margin gating with the noise specialist changes nothing (noisy rows are not low-margin
  enough for the inner CV to defer them).

## Noise specialists (confirmed, 3 seeds × 10 stress seeds)
- SVM trained with noise 1.0 on both augmented copies: alone 97.61 clean (WORSE, McNemar p ≤ 0.03 on every seed),
  p5 87.68. HGB noise 1.0 alone: 97.43, p5 86.87.
- `soft_platt_Jrob[SVM+HGB+svm_noise1.0]`: **98.09 ± 0.05 clean, stress mean 95.59, p5 87.80 (+1.00), held-out 94.29
  (+0.77)**; verdicts ADOPT / EQUIV / EQUIV. `soft_platt_Jrob[SVM+HGB+hgb_noise1.0]`: 98.10 / 95.60 / 87.80 / 94.30,
  EQUIV / EQUIV / ADOPT. The mean p5 gain sits exactly on the +1 threshold and passes on only 1 of 3 seeds: **not a
  robust ADOPT.** Screening (seed 0) had shown +1.08; the shrinkage on new seeds is the expected winner's curse.
- Same members with the plain J objective (`soft_platt`) keep the clean gain (98.14, p ≤ 0.05 on all seeds) but p5 is
  only 87.18: the inner objective decides the clean/robustness trade-off.

## Engineering note
- A race between concurrent `evaluate_ens.py` processes (each rewrote the whole `leaderboard.json`) lost ~90 entries
  around 03:50; the store is now one file per entry (`results/lb/`, merged by `ens_core.lb_load`) and the lost entries
  were re-evaluated from the cached scores (scores were never affected).

## Laplacian (L1) kernel SVM (screening, seed 0, 3 stress seeds; precomputed kernel, clip ±2, mix0.5, C 2³)
- γ 2⁻⁹: 97.68 clean (McNemar vs SVM 45/60, p = 0.17), stress mean 95.06, p5 85.99, held-out 93.58 → EQUIV;
  γ 2⁻¹⁰: 97.45 → WORSE. As a member it adds nothing (soft vote ≡ SVM_REF; stack with HGB 98.11–98.17 / p5 87.3–87.4,
  same as without it). Per scenario it does what the theory predicts: better on spikes (S6 5%: 91.3 vs 89.7, S6 1%:
  97.1 vs 96.5) but worse on heavy noise (S5 1.0: 85.6 vs 86.8), so p5 drops. Cost: ~15 min per outer fit + score
  (L1 distances to ~6k support vectors cannot use BLAS), so it was not confirmed or tuned further.

## XGBoost X3: row / column sampling (screening, depth 4, lr 0.2, 100/250 trees)
- Column sampling helps robustness a little, as `max_features` did for HGB: colsample_bytree 0.3 at 250 trees has the
  best inner J of all XGB fits (96.27 vs 96.11 without sampling, 96.22 for 500 unsampled trees), p5 85.27 (+0.9),
  held-out 94.22; colsample_bynode 0.1 gives the highest XGB p5 (85.75). Row subsampling (0.5 / 0.8) is neutral.
- Still ~1.5 pt of p5 below the SVM, so the XGB-vs-SVM verdict does not change.
- **Confirmed** (3 seeds × 10 stress seeds, `confirm_xgb3`): cst0.3 97.97 ± 0.07 / 95.25 / p5 85.12 / 94.12, csn0.1
  97.89 ± 0.04 / 95.22 / 85.11 / 94.06, both WORSE ×3 vs the SVM; inner J 96.22 for both vs 96.13 for `xgb_d4_n500`
  (a tie). In the ensembles: soft_platt_Jrob[SVM+cst0.3+SVMnoise1.0] 98.03 / 95.60 / 87.84 / 94.36 ADOPT ×3;
  with csn0.1 98.03 ± 0.14 / 87.75 ± 0.52 ADOPT, ADOPT, EQUIV\*; stack_lr[SVM+cst0.3] 98.18 / 95.90 / 87.26 / 94.73.

## XGBoost X2: learning rate × trees (screening, depth 4, mix0.5)
- lr 0.05 needs 1,000 trees to reach the lr-0.2 / 500 level (inner J 96.18, clean 98.07, p5 84.43); lr 0.1 peaks at
  1,000 trees (96.22, = finalist; p5 84.50); lr 0.3 at 250 trees is 96.07. Smaller steps buy nothing on robustness
  and cost 2× the trees (latency ~linear in trees). lr 0.2 / 500 stays the choice.

## XGBoost X4: regularisation and binning (screening, depth 4, lr 0.2, 100/250 trees)
- Every regulariser lowers inner J at 250 trees (vs 96.11 unregularised): lambda 5 96.10, lambda 20 96.04,
  min_child_weight 5/20/50 96.06/95.92/95.74, alpha 1 95.98, gamma 0.5/2 95.65/95.05. The trees are already small
  (depth 4) and the data are clean-labelled, so extra shrinkage only underfits. Coarser binning is neutral to
  slightly positive (max_bin 32: 96.18, clean 98.13; 64: 96.15) — a free latency/memory saving, not an accuracy one.

## XGBoost X5: dart and gblinear (screening; small grid)
- dart (depth 4, lr 0.2, 250 trees, skip_drop 0.5, rate_drop 0.1 / 0.3): inner J 95.95 / 95.96, clean 97.88, p5
  84.0–84.3 → below plain gbtree at the same size (96.11); no gain.
- gblinear (lr 0.5, 200 rounds, lambda 0 / 1): inner J 92.5 / 90.6, clean 96.4 / 92.1, p5 60.5 / 79.2 — a linear model
  on these features is far worse (even the sklearn LR member, 96.5 clean / p5 79.8, beats it); shown only as a contrast.

## Deployable final models (fitted on A + B; `final_fit.py`, `final_latency.py`)
- `models/final_svm_ref.joblib`, `models/final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib` (recommended, the ADOPT
  configuration), `models/final_stack_lr_SVM+XGB.joblib`, each with a JSON sidecar (members, specs, combiner state,
  inner-OOF J, latency, study metrics of the configuration).
- Combiner state fitted on inner 5-fold OOF over the 7,209 original A+B rows (clean + 13 stress scenarios):
  Jrob soft-vote weights SVM 0.2 / XGB 0.5 / SVMnoise1.0 0.3 (within the range seen per fold: SVM 0.1–0.4, XGB
  0.2–0.5, specialist 0.3–0.4); stacking LR C = 10. Inner-OOF J on A+B: SVM 95.90, soft_platt_Jrob 96.26, stack 96.46
  (same ordering as in the per-device study).
- Checks: `predict_row` on raw 561-vectors == batch `predict` on 2,000 rows (700 A + 700 B clean, 300 with 5 NaN
  cells, 300 with noise 0.5) for all three, 100 %. Also re-checked on all 13 per-fold models (100 %).


## Leaderboard: confirm3x10

| config | inner J | clean A→B | clean B→A | clean avg | McNemar vs SVM (b/c, p) | stress mean | p5 | held-out | sit/stand R | latency µs | verdicts vs SVM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stack_lr[SVM+g-7+g-9+HGB+xgb_d4_n500] | 96.94 | 98.23 | 98.23 | 98.23 ± 0.02 | 49/25, 0.01; 55/33, 0.03; 49/24, 0.01 | 96.04 ± 0.02 | 87.44 ± 0.12 | 94.87 | 96.3/95.4 | 6941 | EQUIV*, EQUIV*, EQUIV* |
| stack_lr[SVM+HGB+LR] | 96.88 | 98.16 | 98.24 | 98.20 ± 0.05 | 46/20, 0.00; 49/31, 0.06; 50/30, 0.03 | 95.89 ± 0.02 | 87.31 ± 0.07 | 94.66 | 96.4/95.1 |  | WORSE, EQUIV, EQUIV |
| soft_platt_cleanOOF[SVM+HGB+LR] | 96.66 | 98.07 | 98.32 | 98.19 ± 0.08 | 52/24, 0.00; 31/14, 0.02; 43/26, 0.05 | 95.60 ± 0.03 | 86.67 ± 0.16 | 94.29 | 95.8/95.8 |  | WORSE, EQUIV, EQUIV |
| stack_lr[SVM+HGB+hgb_final_noise1.0] | 96.89 | 98.10 | 98.27 | 98.19 ± 0.04 | 48/24, 0.01; 48/30, 0.05; 49/30, 0.04 | 95.91 ± 0.01 | 87.88 ± 0.18 | 94.68 | 96.1/95.2 |  | EQUIV*, EQUIV, ADOPT |
| stack_lr_cleanOOF[SVM+HGB+LR] |  | 98.19 | 98.18 | 98.18 ± 0.04 | 52/28, 0.01; 55/38, 0.10; 52/33, 0.05 | 94.77 ± 0.08 | 83.60 ± 0.91 | 93.74 | 96.3/95.2 |  | WORSE, WORSE, WORSE |
| stack_lr[SVM+xgb_d4_cst0.3_n250] | 96.79 | 98.22 | 98.15 | 98.18 ± 0.00 | 50/29, 0.02; 51/34, 0.08; 56/34, 0.03 | 95.90 ± 0.01 | 87.26 ± 0.03 | 94.73 | 96.0/95.4 | 744 | EQUIV, EQUIV, EQUIV* |
| soft_platt_cleanOOF[SVM+HGB] | 96.69 | 98.10 | 98.26 | 98.18 ± 0.06 | 43/21, 0.01; 37/17, 0.01; 43/26, 0.05 | 95.62 ± 0.03 | 86.70 ± 0.20 | 94.32 | 95.8/95.8 | 5527 | WORSE, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+HGB] | 96.69 | 98.16 | 98.20 | 98.18 ± 0.04 | 28/8, 0.00; 32/12, 0.00; 34/15, 0.01 | 95.61 ± 0.02 | 87.07 ± 0.17 | 94.26 | 95.8/95.7 | 5527 | EQUIV, EQUIV, EQUIV |
| stack_lr[SVM+HGB] | 96.81 | 98.15 | 98.20 | 98.17 ± 0.04 | 44/27, 0.06; 48/30, 0.05; 51/28, 0.01 | 95.84 ± 0.02 | 87.24 ± 0.18 | 94.59 | 96.2/95.0 | 5527 | EQUIV, EQUIV, WORSE |
| soft_platt[SVM+HGB+HGBmix1.0] | 96.73 | 98.10 | 98.23 | 98.17 ± 0.06 | 45/25, 0.02; 38/18, 0.01; 53/36, 0.09 | 95.68 ± 0.02 | 87.09 ± 0.11 | 94.35 | 95.8/95.7 |  | EQUIV, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+HGB+xgb_d4_n500] | 96.71 | 98.14 | 98.20 | 98.17 ± 0.05 | 27/8, 0.00; 30/10, 0.00; 27/9, 0.00 | 95.59 ± 0.02 | 87.15 ± 0.17 | 94.23 | 95.8/95.6 | 6136 | EQUIV, EQUIV, EQUIV |
| stack_lr[SVM+HGB+xgb_d4_n500] | 96.84 | 98.16 | 98.18 | 98.17 ± 0.01 | 50/29, 0.02; 53/38, 0.14; 54/33, 0.03 | 95.94 ± 0.01 | 87.29 ± 0.07 | 94.78 | 96.1/95.2 | 6136 | EQUIV, EQUIV, EQUIV |
| stack_lr[svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.79 | 98.12 | 98.21 | 98.16 ± 0.06 | 46/31, 0.11; 51/31, 0.04; 50/29, 0.02 | 95.80 ± 0.02 | 87.01 ± 0.04 | 94.58 | 96.1/95.3 |  | EQUIV, EQUIV, EQUIV |
| soft_equal[SVM+HGB] | 96.66 | 98.16 | 98.17 | 98.16 ± 0.06 | 28/8, 0.00; 32/12, 0.00; 26/10, 0.01 | 95.60 ± 0.03 | 87.16 ± 0.05 | 94.24 | 95.9/95.5 | 5527 | EQUIV, EQUIV, EQUIV |
| gate[SVM+HGB] | 96.66 | 98.16 | 98.17 | 98.16 ± 0.06 | 28/8, 0.00; 32/12, 0.00; 26/10, 0.01 | 95.60 ± 0.03 | 87.16 ± 0.05 | 94.24 | 95.9/95.5 | 5527 | EQUIV, EQUIV, EQUIV |
| stack_lr[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.82 | 98.17 | 98.15 | 98.16 ± 0.01 | 48/29, 0.04; 50/34, 0.10; 56/36, 0.05 | 95.95 ± 0.03 | 87.59 ± 0.07 | 94.74 | 96.2/95.1 | 7206 | EQUIV, EQUIV, EQUIV |
| stack_lr[SVM+xgb_d4_n500] | 96.79 | 98.09 | 98.22 | 98.16 ± 0.04 | 48/30, 0.05; 53/35, 0.07; 50/32, 0.06 | 95.90 ± 0.02 | 87.24 ± 0.02 | 94.74 | 95.9/95.3 | 891 | EQUIV, EQUIV, EQUIV |
| stack_lr[SVM+xgb_d4_csn0.1_n250] | 96.78 | 98.09 | 98.22 | 98.16 ± 0.04 | 47/30, 0.07; 52/34, 0.07; 52/33, 0.05 | 95.87 ± 0.01 | 87.37 ± 0.14 | 94.69 | 95.9/95.3 |  | EQUIV, EQUIV, EQUIV |
| stack_lr_cleanOOF[SVM+HGB] |  | 98.10 | 98.21 | 98.15 ± 0.01 | 55/36, 0.06; 49/35, 0.16; 60/40, 0.06 | 95.23 ± 0.04 | 85.48 ± 0.19 | 94.22 | 96.0/95.1 | 5527 | WORSE, WORSE, EQUIV |
| soft_platt[SVM+HGB+LR] | 96.70 | 98.12 | 98.18 | 98.15 ± 0.06 | 37/21, 0.05; 32/12, 0.00; 35/18, 0.03 | 95.61 ± 0.02 | 86.94 ± 0.31 | 94.29 | 95.8/95.6 |  | EQUIV, EQUIV, EQUIV |
| logsoft_platt[SVM+HGB+LR] | 96.71 | 98.09 | 98.20 | 98.14 ± 0.11 | 48/28, 0.03; 32/11, 0.00; 38/28, 0.27 | 95.63 ± 0.02 | 86.92 ± 0.18 | 94.34 | 95.7/95.7 |  | EQUIV, EQUIV, EQUIV |
| soft_platt[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.73 | 98.10 | 98.18 | 98.14 ± 0.05 | 37/21, 0.05; 36/18, 0.02; 38/21, 0.04 | 95.66 ± 0.06 | 87.18 ± 0.37 | 94.34 | 95.8/95.5 | 6504 | EQUIV, EQUIV, EQUIV |
| soft_platt[SVM+HGB+xgb_d4_n500] | 96.74 | 98.01 | 98.26 | 98.14 ± 0.07 | 43/30, 0.16; 47/28, 0.04; 33/15, 0.01 | 95.71 ± 0.04 | 87.07 ± 0.07 | 94.46 | 95.5/96.0 | 6136 | EQUIV, EQUIV, EQUIV |
| soft_platt[SVM+HGB] | 96.70 | 98.08 | 98.20 | 98.14 ± 0.08 | 37/21, 0.05; 32/12, 0.00; 36/22, 0.09 | 95.61 ± 0.02 | 87.02 ± 0.18 | 94.29 | 95.8/95.7 | 5527 | EQUIV, EQUIV, EQUIV |
| gate_Jrob[SVM+HGB] | 96.63 | 98.16 | 98.10 | 98.13 ± 0.12 | 28/8, 0.00; 32/12, 0.00; 14/5, 0.06 | 95.48 ± 0.23 | 86.99 ± 0.30 | 94.11 | 95.8/95.5 | 5527 | EQUIV, EQUIV, EQUIV |
| soft_lrcal[SVM+HGB+LR] | 96.90 | 98.05 | 98.20 | 98.12 ± 0.09 | 39/28, 0.22; 38/27, 0.21; 48/23, 0.00 | 95.77 ± 0.03 | 87.16 ± 0.28 | 94.56 | 96.1/94.9 |  | EQUIV, EQUIV, WORSE |
| soft_platt[SVM+xgb_d4_n500] | 96.66 | 98.05 | 98.20 | 98.12 ± 0.09 | 35/24, 0.19; 48/28, 0.03; 30/14, 0.02 | 95.64 ± 0.05 | 86.93 ± 0.05 | 94.37 | 95.6/95.9 | 891 | EQUIV, EQUIV, EQUIV |
| logsoft_platt[SVM+HGB] | 96.72 | 98.06 | 98.19 | 98.12 ± 0.09 | 45/26, 0.03; 32/14, 0.01; 38/28, 0.27 | 95.63 ± 0.02 | 86.94 ± 0.17 | 94.33 | 95.7/95.6 | 5527 | EQUIV, EQUIV, EQUIV |
| gate[SVM+HGB+xgb_d4_n500] | 96.67 | 98.05 | 98.18 | 98.11 ± 0.05 | 25/5, 0.00; 23/12, 0.09; 24/10, 0.02 | 95.56 ± 0.01 | 87.19 ± 0.05 | 94.22 | 95.8/95.4 | 6136 | EQUIV, EQUIV, EQUIV |
| soft_platt[svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.71 | 98.07 | 98.16 | 98.11 ± 0.06 | 46/26, 0.02; 36/28, 0.38; 40/23, 0.04 | 95.61 ± 0.01 | 86.73 ± 0.22 | 94.31 | 95.5/95.6 |  | EQUIV, EQUIV, EQUIV |
| soft_platt[SVM+g-7+g-9+HGB+xgb_d4_n500] | 96.76 | 98.01 | 98.21 | 98.11 ± 0.06 | 38/20, 0.03; 38/31, 0.47; 32/13, 0.01 | 95.66 ± 0.05 | 86.98 ± 0.06 | 94.36 | 95.7/95.7 |  | EQUIV, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+xgb_d4_n500] | 96.62 | 98.07 | 98.15 | 98.11 ± 0.03 | 27/13, 0.04; 27/13, 0.04; 30/14, 0.02 | 95.59 ± 0.00 | 87.11 ± 0.14 | 94.28 | 95.6/95.6 | 891 | EQUIV, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+HGB+hgb_final_noise1.0] | 96.69 | 97.91 | 98.30 | 98.10 ± 0.01 | 29/14, 0.03; 33/22, 0.18; 44/27, 0.06 | 95.60 ± 0.02 | 87.80 ± 0.28 | 94.30 | 95.9/95.6 |  | EQUIV, EQUIV, ADOPT |
| soft_lrcal[SVM+HGB] | 96.90 | 98.01 | 98.20 | 98.10 ± 0.10 | 39/28, 0.22; 33/26, 0.43; 48/23, 0.00 | 95.76 ± 0.02 | 87.21 ± 0.34 | 94.56 | 96.1/94.8 | 5527 | EQUIV, EQUIV, WORSE |
| stack_lr[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.80 | 98.10 | 98.11 | 98.10 ± 0.06 | 47/31, 0.09; 40/33, 0.48; 52/32, 0.04 | 95.85 ± 0.01 | 87.46 ± 0.12 | 94.59 | 96.3/94.7 | 6504 | EQUIV, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+SVMmix1.0+HGB+HGBmix1.0] | 96.70 | 98.10 | 98.09 | 98.09 ± 0.08 | 27/15, 0.09; 34/17, 0.02; 30/19, 0.15 | 95.55 ± 0.07 | 87.47 ± 0.16 | 94.13 | 95.7/95.5 |  | EQUIV, EQUIV, EQUIV |
| soft_platt_Jrob[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.67 | 98.15 | 98.02 | 98.09 ± 0.05 | 38/22, 0.05; 39/27, 0.17; 23/12, 0.09 | 95.59 ± 0.13 | 87.80 ± 0.15 | 94.29 | 95.6/95.3 | 6504 | ADOPT, EQUIV, EQUIV |
| soft_equal[SVM+SVMmix1.0+HGB+HGBmix1.0] | 96.60 | 98.06 | 98.02 | 98.04 ± 0.03 | 24/11, 0.04; 22/16, 0.42; 20/10, 0.10 | 95.51 ± 0.03 | 87.70 ± 0.20 | 94.04 | 95.5/95.3 |  | EQUIV, EQUIV, ADOPT |
| soft_platt_Jrob[SVM+xgb_d4_cst0.3_n250+svm_C3_g-8_clip2_noise1.0] | 96.60 | 97.94 | 98.12 | 98.03 ± 0.02 | 37/29, 0.39; 35/28, 0.45; 28/16, 0.10 | 95.60 ± 0.06 | 87.84 ± 0.14 | 94.36 | 95.2/95.5 | 1581 | ADOPT, ADOPT, ADOPT |
| soft_platt_Jrob[SVM+xgb_d4_csn0.1_n250+svm_C3_g-8_clip2_noise1.0] | 96.62 | 97.97 | 98.09 | 98.03 ± 0.14 | 25/17, 0.28; 22/25, 0.77; 39/17, 0.01 | 95.57 ± 0.05 | 87.75 ± 0.52 | 94.30 | 95.4/95.4 |  | ADOPT, ADOPT, EQUIV* |
| soft_platt_Jrob[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.67 | 98.02 | 98.03 | 98.03 ± 0.04 | 36/24, 0.15; 32/25, 0.43; 20/13, 0.30 | 95.59 ± 0.13 | 87.90 ± 0.15 | 94.30 | 95.5/95.1 | 7206 | ADOPT, ADOPT, ADOPT |
| single:xgb_d4_n500 | 96.13 | 97.80 | 98.17 | 97.98 ± 0.06 | 72/63, 0.49; 72/67, 0.73; 75/72, 0.87 | 95.19 ± 0.02 | 84.29 ± 0.27 | 94.03 | 95.3/96.1 | 486 | WORSE, WORSE, WORSE |
| soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.59 | 97.99 | 97.97 | 97.98 ± 0.04 | 35/25, 0.24; 20/20, 1.00; 22/15, 0.32 | 95.55 ± 0.11 | 87.94 ± 0.28 | 94.28 | 95.3/95.3 | 1828 | ADOPT, ADOPT, ADOPT |
| single:xgb_d4_cst0.3_n250 | 96.22 | 97.78 | 98.17 | 97.97 ± 0.07 | 74/62, 0.35; 70/72, 0.93; 70/65, 0.73 | 95.25 ± 0.01 | 85.12 ± 0.14 | 94.12 | 95.0/96.3 | 398 | WORSE, WORSE, WORSE |
| single:hgb_final | 96.36 | 97.84 | 98.10 | 97.97 ± 0.08 | 76/68, 0.56; 65/59, 0.65; 69/69, 1.00 | 95.23 ± 0.05 | 84.78 ± 0.13 | 94.05 | 95.4/95.5 | 4850 | WORSE, WORSE, WORSE |
| soft_equal[SVM+HGB+LR] | 96.37 | 97.91 | 98.03 | 97.97 ± 0.06 | 16/15, 1.00; 18/14, 0.60; 17/8, 0.11 | 95.18 ± 0.06 | 86.24 ± 0.17 | 93.70 | 95.6/94.8 |  | EQUIV, EQUIV, EQUIV |
| single:xgb_d4_n250 | 96.08 | 97.69 | 98.22 | 97.96 ± 0.09 | 77/67, 0.45; 74/71, 0.87; 75/77, 0.94 | 95.09 ± 0.05 | 84.15 ± 0.26 | 93.95 | 95.3/96.1 | 405 | WORSE, WORSE, WORSE |
| rank[SVM+HGB+LR] | 96.43 | 97.69 | 98.17 | 97.93 ± 0.10 | 65/58, 0.59; 44/41, 0.83; 52/57, 0.70 | 95.28 ± 0.11 | 86.54 ± 0.19 | 93.84 | 96.4/94.8 |  | EQUIV, EQUIV, EQUIV |
| single:xgb_d3_n500 | 96.17 | 97.73 | 98.10 | 97.91 ± 0.09 | 76/67, 0.50; 68/73, 0.74; 70/72, 0.93 | 95.09 ± 0.02 | 84.09 ± 0.24 | 93.98 | 95.1/95.9 | 493 | WORSE, WORSE, WORSE |
| vote[SVM+HGB+LR] |  | 97.84 | 97.97 | 97.91 ± 0.05 | 20/22, 0.88; 22/21, 1.00; 21/20, 1.00 | 95.12 ± 0.08 | 86.15 ± 0.11 | 93.66 | 95.4/94.7 |  | EQUIV, EQUIV, EQUIV |
| single:svm_C3_g-8_clip2_mix0.5 | 96.29 | 97.86 | 97.95 | 97.91 ± 0.04 | 0/0, 1.00; 0/0, 1.00; 0/0, 1.00 | 95.03 ± 0.06 | 86.80 ± 0.17 | 93.52 | 95.4/94.6 | 435 | EQUIV, EQUIV, EQUIV |
| gate[SVM+HGB+LR] | 96.34 | 97.89 | 97.92 | 97.91 ± 0.04 | 2/2, 1.00; 2/2, 1.00; 3/3, 1.00 | 95.11 ± 0.06 | 86.75 ± 0.12 | 93.59 | 95.3/94.7 |  | EQUIV, EQUIV, EQUIV |
| gate[SVM+LR] | 96.30 | 97.86 | 97.93 | 97.90 ± 0.03 | 0/0, 1.00; 0/1, 1.00; 0/1, 1.00 | 95.03 ± 0.06 | 86.74 ± 0.20 | 93.52 | 95.3/94.6 |  | EQUIV, EQUIV, EQUIV |
| soft_platt[SVM+LR] | 96.29 | 97.86 | 97.92 | 97.89 ± 0.04 | 0/1, 1.00; 0/1, 1.00; 0/1, 1.00 | 95.02 ± 0.06 | 86.70 ± 0.18 | 93.52 | 95.3/94.6 |  | EQUIV, EQUIV, EQUIV |
| logsoft_platt[SVM+LR] | 96.29 | 97.86 | 97.92 | 97.89 ± 0.04 | 0/1, 1.00; 0/1, 1.00; 0/1, 1.00 | 95.01 ± 0.06 | 86.66 ± 0.18 | 93.52 | 95.3/94.6 |  | EQUIV, EQUIV, EQUIV |
| soft_platt_cleanOOF[SVM+LR] | 96.29 | 97.86 | 97.92 | 97.89 ± 0.04 | 0/1, 1.00; 0/1, 1.00; 0/1, 1.00 | 95.02 ± 0.06 | 86.70 ± 0.19 | 93.52 | 95.3/94.6 |  | EQUIV, EQUIV, EQUIV |
| single:xgb_d4_csn0.1_n250 | 96.22 | 97.72 | 98.06 | 97.89 ± 0.04 | 74/71, 0.87; 70/75, 0.74; 70/72, 0.93 | 95.22 ± 0.03 | 85.11 ± 0.14 | 94.06 | 95.1/96.1 |  | WORSE, WORSE, WORSE |
| cal_single:svm_platt | 96.29 | 97.86 | 97.91 | 97.89 ± 0.04 | 0/1, 1.00; 0/1, 1.00; 0/2, 0.50 | 95.02 ± 0.06 | 86.67 ± 0.21 | 93.52 | 95.3/94.6 | 462 | EQUIV, EQUIV, EQUIV |
| gate[SVM+svm_C3_g-8_clip2_noise1.0] | 96.30 | 97.86 | 97.90 | 97.88 ± 0.04 | 0/2, 0.50; 0/1, 1.00; 0/2, 0.50 | 95.02 ± 0.05 | 86.83 ± 0.14 | 93.52 | 95.3/94.6 |  | EQUIV, EQUIV, EQUIV |
| rank[SVM+HGB] | 96.43 | 97.67 | 98.09 | 97.88 ± 0.08 | 68/64, 0.79; 45/49, 0.76; 54/60, 0.64 | 95.32 ± 0.14 | 86.71 ± 0.27 | 93.90 | 96.3/94.7 | 5527 | EQUIV, EQUIV, EQUIV |
| single:svm_C3_g-8_clip1.5_mix0.5 | 96.34 | 97.79 | 97.92 | 97.85 ± 0.09 | 16/13, 0.71; 10/24, 0.02; 14/14, 1.00 | 95.08 ± 0.01 | 86.45 ± 0.03 | 93.64 | 95.1/94.7 |  | EQUIV, EQUIV, EQUIV |
| single:xgb_d3_n250 | 96.07 | 97.62 | 98.04 | 97.83 ± 0.13 | 80/75, 0.75; 65/74, 0.50; 73/85, 0.38 | 94.92 ± 0.02 | 83.92 ± 0.13 | 93.79 | 95.1/95.6 |  | WORSE, WORSE, WORSE |
| stack_lr[SVM+LR] | 96.31 | 97.67 | 97.92 | 97.79 ± 0.05 | 20/29, 0.25; 25/32, 0.43; 21/29, 0.32 | 95.16 ± 0.04 | 86.68 ± 0.22 | 93.64 | 95.9/93.5 |  | EQUIV, EQUIV, EQUIV |
| single:svm_C3_g-8_clip2_mix1.0 | 96.15 | 97.76 | 97.73 | 97.75 ± 0.04 | 5/18, 0.01; 3/14, 0.01; 3/13, 0.02 | 94.85 ± 0.07 | 87.03 ± 0.08 | 93.11 | 95.2/94.2 |  | EQUIV, EQUIV, EQUIV |
| single:hgb_final_mix1.0 | 96.13 | 97.59 | 97.90 | 97.74 ± 0.02 | 68/78, 0.46; 66/80, 0.28; 66/77, 0.40 | 95.03 ± 0.05 | 86.07 ± 0.13 | 93.58 | 94.9/95.3 |  | EQUIV, WORSE, EQUIV |
| single:svm_C1_g-7.5_clip1.5_mix0.5 | 96.29 | 97.62 | 97.85 | 97.74 ± 0.05 | 13/23, 0.13; 13/32, 0.01; 14/21, 0.31 | 95.07 ± 0.03 | 86.98 ± 0.14 | 93.77 | 94.4/94.6 |  | EQUIV, EQUIV, EQUIV |
| stack_lr_cleanOOF[SVM+LR] |  | 97.76 | 97.72 | 97.74 ± 0.08 | 15/32, 0.02; 19/34, 0.05; 18/22, 0.64 | 93.98 ± 0.04 | 81.68 ± 0.50 | 92.70 | 95.4/94.2 |  | WORSE, WORSE, WORSE |
| soft_lrcal[SVM+LR] | 96.49 | 97.62 | 97.83 | 97.73 ± 0.01 | 18/31, 0.09; 22/37, 0.07; 21/32, 0.17 | 95.08 ± 0.07 | 86.78 ± 0.19 | 93.53 | 95.8/93.5 |  | EQUIV, EQUIV, EQUIV |
| soft_equal[SVM+LR] | 95.93 | 97.73 | 97.72 | 97.73 ± 0.04 | 5/16, 0.03; 2/16, 0.00; 3/17, 0.00 | 94.37 ± 0.09 | 84.58 ± 0.37 | 92.79 | 95.1/94.6 |  | WORSE, WORSE, WORSE |
| cal_single:svm_lrcal | 96.49 | 97.62 | 97.82 | 97.72 ± 0.02 | 18/31, 0.09; 22/37, 0.07; 20/32, 0.13 | 95.10 ± 0.04 | 86.90 ± 0.09 | 93.56 | 95.8/93.4 | 462 | EQUIV, EQUIV, EQUIV |
| single:svm_C3_g-9_clip2_mix0.5 | 96.14 | 97.65 | 97.78 | 97.72 ± 0.14 | 13/16, 0.71; 10/26, 0.01; 8/30, 0.00 | 94.78 ± 0.08 | 85.88 ± 0.03 | 93.22 | 94.8/94.2 | 396 | EQUIV, WORSE, WORSE |
| single:xgb_d4_n100 | 95.68 | 97.44 | 97.95 | 97.69 ± 0.03 | 79/91, 0.40; 70/88, 0.18; 68/84, 0.22 | 94.59 ± 0.01 | 83.28 ± 0.18 | 93.45 | 94.5/95.8 |  | WORSE, WORSE, WORSE |
| single:svm_C3_g-7_clip2_mix0.5 | 95.84 | 97.74 | 97.64 | 97.69 ± 0.06 | 13/31, 0.01; 20/39, 0.02; 19/28, 0.24 | 94.37 ± 0.01 | 81.79 ± 0.07 | 93.30 | 94.9/94.9 | 506 | WORSE, WORSE, WORSE |
| stack_lr[SVM+svm_C3_g-8_clip2_noise1.0] | 96.30 | 97.58 | 97.77 | 97.67 ± 0.08 | 18/28, 0.18; 22/47, 0.00; 21/36, 0.06 | 95.12 ± 0.01 | 87.40 ± 0.12 | 93.61 | 95.7/93.3 |  | EQUIV, WORSE, EQUIV |
| single:svm_C3_g-8_clip2_noise1.0 | 95.88 | 97.60 | 97.63 | 97.61 ± 0.05 | 16/35, 0.01; 13/41, 0.00; 17/33, 0.03 | 94.62 ± 0.04 | 87.68 ± 0.08 | 93.18 | 94.8/94.1 | 465 | WORSE, WORSE, WORSE |
| single:hgb_final_noise1.0 | 95.80 | 97.36 | 97.50 | 97.43 ± 0.03 | 59/93, 0.01; 58/97, 0.00; 56/86, 0.01 | 94.53 ± 0.03 | 86.87 ± 0.12 | 93.21 | 94.0/95.1 | 4960 | WORSE, WORSE, WORSE |
| single:xgb_d3_n100 | 95.49 | 97.07 | 97.64 | 97.36 ± 0.06 | 71/112, 0.00; 62/107, 0.00; 71/104, 0.01 | 94.26 ± 0.05 | 82.77 ± 0.21 | 93.10 | 93.8/95.4 |  | WORSE, WORSE, WORSE |
| rank[SVM+LR] | 95.53 | 96.94 | 97.15 | 97.05 ± 0.09 | 19/74, 0.00; 16/88, 0.00; 18/77, 0.00 | 94.42 ± 0.05 | 86.51 ± 0.20 | 93.17 | 96.3/91.7 |  | WORSE, WORSE, WORSE |
| single:lr_C1_clip2 | 94.13 | 96.63 | 96.53 | 96.58 ± 0.09 | 28/127, 0.00; 29/120, 0.00; 32/129, 0.00 | 92.01 ± 0.09 | 78.96 ± 0.45 | 90.20 | 93.2/93.2 | 314 | WORSE, WORSE, WORSE |

## Leaderboard: screen

| config | inner J | clean A→B | clean B→A | clean avg | McNemar vs SVM (b/c, p) | stress mean | p5 | held-out | sit/stand R | latency µs | verdicts vs SVM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| soft_platt[svm_C3_g-8_clip2_base+HGB] | 96.77 | 98.22 | 98.39 | 98.31 | 52/22, 0.00 | 95.54 | 85.60 | 94.28 | 96.2/95.8 |  | WORSE |
| soft_platt_cleanOOF[SVM+HGB+LR] | 96.74 | 98.14 | 98.42 | 98.28 | 52/24, 0.00 | 95.62 | 86.82 | 94.39 | 95.9/96.0 |  | EQUIV* |
| soft_platt[SVM+svm_C3_g-8_clip2_base+HGB] | 96.82 | 98.22 | 98.34 | 98.28 | 38/10, 0.00 | 95.69 | 87.07 | 94.41 | 96.1/95.6 |  | EQUIV* |
| stack_lr[SVM+svm_C3_g-8_clip2_noise0.2+HGB] | 96.96 | 98.25 | 98.25 | 98.25 | 54/28, 0.01 | 95.89 | 87.32 | 94.69 | 95.5/95.9 |  | EQUIV* |
| stack_lr[SVM+HGB+LR] | 97.01 | 98.28 | 98.22 | 98.25 | 46/20, 0.00 | 95.93 | 87.29 | 94.67 | 96.3/95.3 |  | EQUIV* |
| stack_lr[svm_C3_g-7_clip2_mix0.5+HGB] | 96.92 | 98.31 | 98.17 | 98.24 | 47/22, 0.00 | 95.89 | 87.10 | 94.83 | 96.3/95.4 |  | EQUIV* |
| soft_platt[svm_C3_g-8_clip2_mix0.3+HGB] | 96.76 | 98.14 | 98.31 | 98.22 | 42/18, 0.00 | 95.60 | 86.38 | 94.37 | 96.1/95.6 |  | EQUIV* |
| stack_lr[SVM+HGB+hgb_final_noise1.0] | 96.95 | 98.17 | 98.28 | 98.22 | 48/24, 0.01 | 95.93 | 88.13 | 94.72 | 96.2/95.3 |  | ADOPT* |
| stack_lr[SVM+g-7+g-9+HGB+xgb_d4_n500] | 97.05 | 98.22 | 98.22 | 98.22 | 49/25, 0.01 | 96.04 | 88.00 | 94.90 | 96.1/95.4 | 6941 | ADOPT* |
| stack_lr_cleanOOF[SVM+HGB+LR] |  | 98.25 | 98.20 | 98.22 | 52/28, 0.01 | 94.81 | 84.71 | 93.65 | 96.4/95.6 |  | WORSE |
| stack_lr[svm_C3_g-8_clip2_base+HGB] | 96.98 | 98.28 | 98.17 | 98.22 | 52/28, 0.01 | 95.86 | 86.93 | 94.61 | 96.1/95.3 |  | EQUIV* |
| soft_platt[svm_C3_g-7_clip2_mix0.5+HGB] | 96.69 | 98.17 | 98.25 | 98.21 | 60/37, 0.03 | 95.51 | 85.82 | 94.32 | 95.6/95.9 |  | WORSE |
| stack_lr[SVM+svm_C3_g-8_clip2_base+HGB] | 96.95 | 98.17 | 98.25 | 98.21 | 52/29, 0.01 | 95.84 | 87.17 | 94.49 | 96.3/95.2 |  | EQUIV* |
| soft_platt[svm_C3_g-8_clip2_noise0.2+HGB] | 96.77 | 98.17 | 98.25 | 98.21 | 48/25, 0.01 | 95.55 | 86.01 | 94.43 | 96.0/95.6 |  | EQUIV* |
| stack_lr[SVM+svm_C3_g-10_clip2_mix0.5+HGB] | 96.96 | 98.22 | 98.20 | 98.21 | 46/23, 0.01 | 95.91 | 87.22 | 94.69 | 96.3/95.2 |  | EQUIV* |
| stack_lr[svm_C3_g-8_clip2_noise0.2+HGB] | 96.95 | 98.28 | 98.14 | 98.21 | 49/26, 0.01 | 95.87 | 87.39 | 94.71 | 96.1/95.2 |  | EQUIV* |
| stack_lr[svm_C3_g-8_clip2_mix1.0+HGB] | 96.90 | 98.34 | 98.09 | 98.21 | 47/24, 0.01 | 95.77 | 87.62 | 94.53 | 96.0/95.5 |  | EQUIV* |
| soft_platt_cleanOOF[SVM+HGB] | 96.78 | 98.14 | 98.25 | 98.20 | 43/21, 0.01 | 95.61 | 86.76 | 94.36 | 96.1/95.7 | 5527 | EQUIV* |
| stack_lr[SVM+svm_C1_g-9_clip2_mix0.5+HGB] | 96.91 | 98.20 | 98.20 | 98.20 | 45/23, 0.01 | 95.89 | 87.13 | 94.72 | 96.3/95.0 |  | EQUIV* |
| stack_lr[SVM+svm_C5_g-9_clip2_mix0.5+HGB] | 96.97 | 98.22 | 98.17 | 98.20 | 45/23, 0.01 | 95.88 | 87.28 | 94.70 | 96.1/95.2 |  | EQUIV* |
| stack_lr[SVM+HGB+xgb_d4_n500+LR] | 97.02 | 98.28 | 98.11 | 98.20 | 47/25, 0.01 | 96.00 | 87.87 | 94.89 | 96.1/95.3 |  | EQUIV* |
| stack_lr[SVM+svm_C3_g-8_clip2_mix0.3+HGB] | 96.96 | 98.31 | 98.09 | 98.20 | 46/24, 0.01 | 95.85 | 87.26 | 94.64 | 96.4/95.0 |  | EQUIV* |
| soft_platt[SVM+svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.80 | 98.09 | 98.28 | 98.18 | 45/24, 0.01 | 95.63 | 87.12 | 94.37 | 96.1/95.6 |  | EQUIV |
| stack_lr[svm_C3_g-8_clip2_mix0.3+HGB] | 96.95 | 98.22 | 98.14 | 98.18 | 48/27, 0.02 | 95.84 | 87.23 | 94.63 | 96.1/95.3 |  | EQUIV |
| stack_lr[SVM+xgb_d4_ss0.8_csn0.3_n250] | 96.81 | 98.22 | 98.14 | 98.18 | 53/32, 0.03 | 95.86 | 87.42 | 94.70 | 95.6/95.5 |  | EQUIV |
| stack_lr[svm_C5_g-8_clip2_mix0.5+HGB] | 96.96 | 98.25 | 98.11 | 98.18 | 48/27, 0.02 | 95.84 | 87.28 | 94.62 | 96.2/95.0 |  | EQUIV |
| stack_lr[SVM+HGB+xgb_d4_n500] | 96.93 | 98.25 | 98.11 | 98.18 | 50/29, 0.02 | 95.95 | 87.67 | 94.82 | 95.9/95.4 | 6136 | EQUIV |
| stack_lr[SVM+svm_C5_g-8_clip2_mix0.5+HGB] | 96.94 | 98.28 | 98.09 | 98.18 | 43/22, 0.01 | 95.83 | 87.31 | 94.61 | 96.1/95.3 |  | EQUIV |
| stack_lr[SVM+xgb_d4_cst0.3_n250] | 96.82 | 98.28 | 98.09 | 98.18 | 50/29, 0.02 | 95.87 | 87.58 | 94.76 | 95.7/95.6 | 744 | EQUIV |
| soft_platt[SVM+HGB+xgb_d4_n500+HGBmix1.0] | 96.87 | 98.00 | 98.34 | 98.17 | 42/22, 0.02 | 95.72 | 87.71 | 94.47 | 95.7/95.8 |  | EQUIV |
| soft_platt[svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.78 | 98.03 | 98.31 | 98.17 | 46/26, 0.02 | 95.61 | 87.00 | 94.32 | 96.0/95.6 |  | EQUIV |
| soft_platt[svm_C3_g-8_clip3_mix0.5+HGB] | 96.68 | 98.06 | 98.28 | 98.17 | 51/31, 0.04 | 95.50 | 86.53 | 94.30 | 95.8/95.9 |  | EQUIV |
| logsoft_platt[SVM+HGB+LR] | 96.78 | 98.09 | 98.25 | 98.17 | 48/28, 0.03 | 95.64 | 87.11 | 94.44 | 96.0/95.8 |  | EQUIV |
| stack_lr[SVM+lapsvm_C3_g-10_clip2+HGB] | 96.91 | 98.11 | 98.22 | 98.17 | 46/26, 0.02 | 95.82 | 87.38 | 94.59 | 96.1/95.0 |  | EQUIV |
| gate[SVM+HGB+xgb_d4_n500] | 96.76 | 98.14 | 98.20 | 98.17 | 25/5, 0.00 | 95.58 | 87.39 | 94.17 | 96.1/95.6 | 6136 | EQUIV |
| soft_equal[bag7+HGBx7] | 96.76 | 98.17 | 98.17 | 98.17 | 45/25, 0.02 | 95.63 | 87.15 | 94.33 | 95.6/95.9 |  | EQUIV |
| soft_equal[SVM+HGB] | 96.76 | 98.20 | 98.14 | 98.17 | 28/8, 0.00 | 95.59 | 87.23 | 94.23 | 96.0/95.6 | 5527 | EQUIV |
| gate[SVM+HGB] | 96.76 | 98.20 | 98.14 | 98.17 | 28/8, 0.00 | 95.59 | 87.23 | 94.23 | 96.0/95.6 | 5527 | EQUIV |
| soft_platt_Jrob[SVM+HGB] | 96.76 | 98.20 | 98.14 | 98.17 | 28/8, 0.00 | 95.59 | 87.23 | 94.23 | 96.0/95.6 | 5527 | EQUIV |
| gate_Jrob[SVM+HGB] | 96.76 | 98.20 | 98.14 | 98.17 | 28/8, 0.00 | 95.59 | 87.23 | 94.23 | 96.0/95.6 | 5527 | EQUIV |
| stack_lr[SVM+svm_C3_g-7_clip2_mix0.5+HGB] | 97.05 | 98.20 | 98.14 | 98.17 | 43/23, 0.02 | 95.88 | 87.31 | 94.67 | 96.5/94.7 |  | EQUIV |
| soft_platt[svm_C5_g-8_clip2_mix0.5+HGB] | 96.79 | 98.20 | 98.14 | 98.17 | 43/23, 0.02 | 95.63 | 86.96 | 94.29 | 95.8/96.0 |  | EQUIV |
| stack_lr[SVM+svm_C3_g-8_clip2_mix1.0+HGB] | 96.92 | 98.31 | 98.03 | 98.17 | 44/24, 0.02 | 95.84 | 87.42 | 94.58 | 96.5/94.7 |  | EQUIV |
| single:xgb_d4_csl0.5_n250 | 96.16 | 98.00 | 98.31 | 98.16 | 78/59, 0.12 | 95.18 | 84.26 | 94.11 | 95.6/96.4 |  | WORSE |
| logsoft_platt[SVM+HGB] | 96.80 | 98.09 | 98.22 | 98.16 | 45/26, 0.03 | 95.63 | 87.20 | 94.38 | 96.1/95.6 | 5527 | EQUIV |
| stack_lr_cleanOOF[SVM+HGB] |  | 98.11 | 98.20 | 98.16 | 55/36, 0.06 | 95.20 | 86.02 | 94.26 | 95.9/95.2 | 5527 | EQUIV |
| stack_lr[SVM+xgb_d3_n500] | 96.86 | 98.11 | 98.20 | 98.16 | 48/29, 0.04 | 95.85 | 87.56 | 94.67 | 95.7/95.4 |  | EQUIV |
| stack_lr[SVM+svm_C3_g-9_clip2_mix0.5+HGB] | 96.97 | 98.14 | 98.17 | 98.16 | 43/24, 0.03 | 95.88 | 87.45 | 94.72 | 96.2/94.9 |  | EQUIV |
| soft_platt[SVM+svm_C5_g-8_clip2_mix0.5+HGB] | 96.79 | 98.14 | 98.17 | 98.16 | 44/25, 0.03 | 95.62 | 87.06 | 94.33 | 95.9/95.9 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_noise0.2+HGB] | 96.82 | 98.17 | 98.14 | 98.16 | 40/21, 0.02 | 95.58 | 86.95 | 94.38 | 96.1/95.6 |  | EQUIV |
| soft_platt_Jrob[SVM+HGB+xgb_d4_n500] | 96.79 | 98.17 | 98.14 | 98.16 | 27/8, 0.00 | 95.58 | 87.30 | 94.21 | 96.0/95.5 | 6136 | EQUIV |
| stack_lr[SVM+HGB+xgb_d3_n500] | 96.91 | 98.20 | 98.11 | 98.16 | 47/28, 0.04 | 95.87 | 87.63 | 94.70 | 95.6/95.4 |  | EQUIV |
| stack_lr[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.90 | 98.22 | 98.09 | 98.16 | 48/29, 0.04 | 95.92 | 88.27 | 94.78 | 96.5/94.6 | 7206 | ADOPT |
| stack_lr[SVM+HGB+svm_C3_g-9_clip2_noise1.0] | 96.90 | 98.25 | 98.06 | 98.16 | 44/25, 0.03 | 95.86 | 87.68 | 94.59 | 96.3/94.8 |  | EQUIV |
| stack_lr[svm_C3_g-8_clip3_mix0.5+HGB] | 96.89 | 98.28 | 98.03 | 98.16 | 47/28, 0.04 | 95.77 | 87.54 | 94.56 | 95.9/95.4 |  | EQUIV |
| soft_equal[SVM+HGB+xgb_d4_n500] | 96.78 | 98.00 | 98.28 | 98.14 | 53/35, 0.07 | 95.72 | 87.15 | 94.56 | 95.5/96.0 | 6136 | EQUIV |
| soft_platt[SVM+g-7+g-9+HGB+xgb_d4_n500] | 96.83 | 98.06 | 98.22 | 98.14 | 38/20, 0.03 | 95.70 | 87.52 | 94.42 | 95.8/95.8 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-9_clip2_mix0.5+HGB] | 96.81 | 98.09 | 98.20 | 98.14 | 42/24, 0.04 | 95.60 | 86.95 | 94.36 | 95.9/95.6 |  | EQUIV |
| stack_lr[svm_C5_g-9_clip2_mix0.5+HGB] | 96.82 | 98.09 | 98.20 | 98.14 | 59/41, 0.09 | 95.74 | 86.93 | 94.46 | 96.6/94.7 |  | EQUIV |
| soft_platt[SVM+svm_C5_g-9_clip2_mix0.5+HGB] | 96.80 | 98.09 | 98.20 | 98.14 | 42/24, 0.04 | 95.61 | 86.95 | 94.37 | 95.9/95.6 |  | EQUIV |
| soft_platt[SVM+svm_C1_g-9_clip2_mix0.5+HGB] | 96.79 | 98.09 | 98.20 | 98.14 | 43/25, 0.04 | 95.60 | 86.95 | 94.35 | 95.9/95.5 |  | EQUIV |
| soft_equal[SVM+xgb_lg7_n500] | 96.73 | 98.11 | 98.17 | 98.14 | 26/8, 0.00 | 95.54 | 87.18 | 94.20 | 96.0/95.6 |  | EQUIV |
| gate[SVM+xgb_lg7_n500] | 96.73 | 98.11 | 98.17 | 98.14 | 26/8, 0.00 | 95.54 | 87.18 | 94.20 | 96.0/95.6 |  | EQUIV |
| gate[SVM+HGB+xgb_lg7_n500] | 96.76 | 98.11 | 98.17 | 98.14 | 24/6, 0.00 | 95.56 | 87.34 | 94.13 | 96.1/95.6 |  | EQUIV |
| stack_lr[SVM+xgb_lg7_n500] | 96.89 | 98.14 | 98.14 | 98.14 | 48/30, 0.05 | 95.85 | 87.41 | 94.68 | 95.8/95.2 |  | EQUIV |
| stack_lr[SVM+HGB+xgb_lg7_n500] | 96.89 | 98.17 | 98.11 | 98.14 | 48/30, 0.05 | 95.88 | 87.75 | 94.68 | 96.0/95.1 |  | EQUIV |
| stack_lr[SVM+xgb_d4_n500] | 96.87 | 98.20 | 98.09 | 98.14 | 48/30, 0.05 | 95.92 | 87.92 | 94.75 | 95.7/95.4 | 891 | EQUIV |
| single:xgb_d4_bin32_n250 | 96.18 | 97.86 | 98.39 | 98.13 | 76/59, 0.17 | 95.08 | 84.69 | 94.14 | 95.5/96.4 |  | WORSE |
| soft_equal[SVM+HGB+xgb_d3_n500] | 96.77 | 98.03 | 98.22 | 98.13 | 54/37, 0.09 | 95.68 | 87.01 | 94.44 | 95.5/95.9 |  | EQUIV |
| stack_lr[SVM+HGB] | 96.91 | 98.11 | 98.14 | 98.13 | 44/27, 0.06 | 95.80 | 87.23 | 94.59 | 96.1/94.8 | 5527 | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_mix0.3+HGB] | 96.78 | 98.11 | 98.14 | 98.13 | 38/21, 0.04 | 95.59 | 86.95 | 94.32 | 96.0/95.6 |  | EQUIV |
| soft_platt[SVM+xgb_lg7_n500] | 96.75 | 98.11 | 98.14 | 98.13 | 29/12, 0.01 | 95.59 | 87.20 | 94.28 | 95.9/95.6 |  | EQUIV |
| soft_platt[SVM+lapsvm_C3_g-10_clip2+HGB] | 96.79 | 98.11 | 98.14 | 98.13 | 34/17, 0.02 | 95.61 | 87.04 | 94.33 | 96.0/95.6 |  | EQUIV |
| soft_platt[SVM+lapsvm_C3_g-9_clip2+HGB] | 96.79 | 98.11 | 98.14 | 98.13 | 34/17, 0.02 | 95.61 | 87.04 | 94.33 | 96.0/95.6 |  | EQUIV |
| stack_lr[svm_C1_g-8_clip2_mix0.5+HGB] | 96.96 | 98.20 | 98.06 | 98.13 | 44/27, 0.06 | 95.79 | 87.45 | 94.60 | 95.8/95.0 |  | EQUIV |
| stack_lr[SVM+xgb_d4_csn0.1_n250] | 96.90 | 98.20 | 98.06 | 98.13 | 47/30, 0.07 | 95.88 | 87.74 | 94.69 | 95.6/95.4 |  | EQUIV |
| stack_lr[SVM+svm_C1_g-8_clip2_mix0.5+HGB] | 96.93 | 98.25 | 98.00 | 98.13 | 44/27, 0.06 | 95.82 | 87.36 | 94.64 | 96.3/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip3_mix0.5+HGB] | 96.78 | 98.06 | 98.17 | 98.11 | 39/23, 0.06 | 95.57 | 87.03 | 94.33 | 95.9/95.6 |  | EQUIV |
| soft_platt[SVM+HGB] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 | 5527 | EQUIV |
| soft_platt[SVM+HGB+LR] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-10_clip2_mix0.5+HGB] | 96.79 | 98.09 | 98.14 | 98.11 | 43/27, 0.07 | 95.58 | 86.89 | 94.32 | 95.9/95.5 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-7_clip2_mix0.5+HGB] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 |  | EQUIV |
| logsoft_platt[SVM+xgb_lg7_n500] | 96.79 | 98.09 | 98.14 | 98.11 | 29/13, 0.02 | 95.60 | 87.46 | 94.31 | 95.9/95.6 |  | EQUIV |
| soft_platt[SVM+HGB+svm_C3_g-9_clip2_noise1.0] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 |  | EQUIV |
| soft_platt[SVM+HGB+xgb_d3_n500] | 96.84 | 98.09 | 98.14 | 98.11 | 34/18, 0.04 | 95.62 | 87.15 | 94.35 | 95.8/95.6 |  | EQUIV |
| soft_platt[SVM+HGB+xgb_lg7_n500] | 96.80 | 98.09 | 98.14 | 98.11 | 26/10, 0.01 | 95.56 | 87.23 | 94.21 | 95.9/95.4 |  | EQUIV |
| soft_platt[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 | 6504 | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_mix1.0+HGB] | 96.78 | 98.09 | 98.14 | 98.11 | 37/21, 0.05 | 95.59 | 86.95 | 94.31 | 96.0/95.6 |  | EQUIV |
| stack_lr[SVM+lapsvm_C3_g-9_clip2+HGB] | 96.88 | 98.09 | 98.14 | 98.11 | 44/28, 0.08 | 95.81 | 87.32 | 94.57 | 96.1/94.8 |  | EQUIV |
| soft_platt[SVM+xgb_d4_cst0.3_n250] | 96.73 | 98.09 | 98.14 | 98.11 | 39/23, 0.06 | 95.62 | 87.50 | 94.37 | 95.6/96.0 |  | EQUIV |
| soft_platt_Jrob[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.73 | 98.17 | 98.06 | 98.11 | 38/22, 0.05 | 95.65 | 88.01 | 94.44 | 95.4/95.4 | 6504 | ADOPT |
| stack_lr[SVM+HGB+xgb_d4_n500+HGBmix1.0] | 96.95 | 98.17 | 98.06 | 98.11 | 50/34, 0.10 | 95.94 | 88.00 | 94.78 | 95.6/95.5 |  | ADOPT |
| stack_lr[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | 96.92 | 98.20 | 98.03 | 98.11 | 47/31, 0.09 | 95.84 | 87.56 | 94.62 | 96.3/94.7 | 6504 | EQUIV |
| stack_lr[SVM+svm_C3_g-8_clip3_mix0.5+HGB] | 96.94 | 98.25 | 97.97 | 98.11 | 43/27, 0.07 | 95.83 | 87.49 | 94.62 | 95.6/95.3 |  | EQUIV |
| stack_lr[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.87 | 98.25 | 97.97 | 98.11 | 46/30, 0.09 | 95.93 | 88.10 | 94.72 | 96.2/94.8 | 1828 | ADOPT |
| single:xgb_d5_n250 | 96.02 | 97.89 | 98.31 | 98.10 | 78/63, 0.24 | 95.12 | 84.44 | 94.06 | 95.0/96.9 |  | WORSE |
| soft_equal[SVM+HGB+xgb_lg7_n500] | 96.72 | 97.95 | 98.25 | 98.10 | 52/37, 0.14 | 95.67 | 87.00 | 94.51 | 95.4/95.9 |  | EQUIV |
| soft_platt[svm_C5_g-9_clip2_mix0.5+HGB] | 96.76 | 98.03 | 98.17 | 98.10 | 42/27, 0.09 | 95.50 | 86.67 | 94.23 | 95.9/95.6 |  | EQUIV |
| soft_platt_Jrob[SVM+HGB+hgb_final_noise1.0] | 96.80 | 98.06 | 98.14 | 98.10 | 29/14, 0.03 | 95.61 | 87.86 | 94.27 | 96.0/95.5 |  | EQUIV |
| vote[SVM+HGB+xgb_lg7_n500] |  | 98.09 | 98.11 | 98.10 | 62/47, 0.18 | 95.58 | 86.47 | 94.44 | 95.6/95.6 |  | EQUIV |
| stack_lr[svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.91 | 98.11 | 98.09 | 98.10 | 46/31, 0.11 | 95.80 | 87.34 | 94.66 | 96.1/94.8 |  | EQUIV |
| soft_platt_Jrob[SVM+SVMmix1.0+HGB] | 96.77 | 98.11 | 98.09 | 98.10 | 29/14, 0.03 | 95.58 | 87.11 | 94.22 | 95.7/95.5 |  | EQUIV |
| stack_lr[SVM+HGB+3spec] | 97.00 | 98.14 | 98.06 | 98.10 | 49/34, 0.12 | 95.88 | 87.94 | 94.70 | 96.5/94.3 |  | ADOPT |
| stack_lr[SVM+svm_C3_g-8_clip1.5_mix0.5+HGB] | 96.94 | 98.20 | 98.00 | 98.10 | 42/27, 0.09 | 95.82 | 87.24 | 94.63 | 95.8/95.0 |  | EQUIV |
| soft_platt[svm_C3_g-9_clip2_mix0.5+HGB] | 96.74 | 97.98 | 98.20 | 98.09 | 43/29, 0.12 | 95.49 | 86.75 | 94.21 | 95.9/95.5 |  | EQUIV |
| soft_platt[SVM+HGB+3spec] | 96.80 | 98.03 | 98.14 | 98.09 | 27/13, 0.04 | 95.58 | 87.87 | 94.23 | 95.9/95.4 |  | EQUIV |
| soft_platt[SVM+HGB+hgb_final_noise1.0] | 96.80 | 98.03 | 98.14 | 98.09 | 27/13, 0.04 | 95.58 | 87.87 | 94.23 | 95.9/95.4 |  | EQUIV |
| gate[SVM+HGB+xgb_d3_n500] | 96.74 | 98.09 | 98.09 | 98.09 | 21/7, 0.01 | 95.53 | 87.40 | 94.13 | 95.9/95.5 |  | EQUIV |
| soft_equal[SVM+xgb_d4_n500] | 96.72 | 98.11 | 98.06 | 98.09 | 27/13, 0.04 | 95.59 | 87.50 | 94.24 | 95.8/95.5 | 891 | EQUIV |
| gate[SVM+xgb_d4_n500] | 96.72 | 98.11 | 98.06 | 98.09 | 27/13, 0.04 | 95.59 | 87.50 | 94.24 | 95.8/95.5 | 891 | EQUIV |
| vote[SVM+HGB+xgb_d4_n500] |  | 98.11 | 98.06 | 98.09 | 62/48, 0.21 | 95.60 | 86.82 | 94.51 | 95.5/95.8 | 6136 | EQUIV |
| soft_platt_Jrob[SVM+xgb_d4_n500] | 96.72 | 98.11 | 98.06 | 98.09 | 27/13, 0.04 | 95.59 | 87.50 | 94.24 | 95.8/95.5 | 891 | EQUIV |
| stack_lr[svm_C1_g-7.5_clip1.5_mix0.5+HGB] | 96.90 | 98.17 | 98.00 | 98.09 | 43/29, 0.12 | 95.83 | 87.64 | 94.67 | 95.8/94.9 |  | EQUIV |
| single:xgb_d4_cst0.5_n250 | 96.17 | 97.78 | 98.36 | 98.07 | 79/66, 0.32 | 95.19 | 84.76 | 94.20 | 95.3/96.2 |  | WORSE |
| single:xgb_lg15_n500 | 96.15 | 97.81 | 98.34 | 98.07 | 77/64, 0.31 | 95.18 | 84.18 | 94.13 | 95.1/96.8 |  | WORSE |
| single:xgb_d5_n500 | 96.10 | 97.89 | 98.25 | 98.07 | 79/66, 0.32 | 95.18 | 84.36 | 94.15 | 95.2/96.7 |  | WORSE |
| vote[SVM+HGB+xgb_d3_n500] |  | 97.95 | 98.20 | 98.07 | 65/52, 0.27 | 95.57 | 86.58 | 94.38 | 95.3/95.8 |  | EQUIV |
| soft_platt[SVM+HGB+xgb_d4_n500] | 96.83 | 97.98 | 98.17 | 98.07 | 43/30, 0.16 | 95.73 | 87.52 | 94.54 | 95.4/96.0 | 6136 | EQUIV |
| soft_platt[SVM+HGB+xgb_d4_n500+LR] | 96.83 | 97.98 | 98.17 | 98.07 | 43/30, 0.16 | 95.73 | 87.52 | 94.54 | 95.4/96.0 |  | EQUIV |
| single:xgb_d4_lr0.05_n1000 | 96.18 | 97.98 | 98.17 | 98.07 | 76/63, 0.31 | 95.17 | 84.43 | 94.13 | 95.5/96.5 |  | WORSE |
| stack_lr[svm_C3_g-9_clip2_mix0.5+HGB] | 96.83 | 98.00 | 98.14 | 98.07 | 54/41, 0.22 | 95.69 | 86.82 | 94.42 | 96.4/94.5 |  | EQUIV |
| single:xgb_d4_bin64_n250 | 96.15 | 98.06 | 98.09 | 98.07 | 76/63, 0.31 | 95.13 | 85.01 | 94.06 | 95.5/96.4 |  | WORSE |
| soft_platt[SVM+xgb_d4_csn0.1_n250] | 96.72 | 98.11 | 98.03 | 98.07 | 42/29, 0.15 | 95.59 | 87.17 | 94.37 | 95.2/96.1 |  | EQUIV |
| single:xgb_lg15_n250 | 96.08 | 97.81 | 98.31 | 98.06 | 78/66, 0.36 | 95.08 | 84.01 | 94.09 | 95.2/96.6 |  | WORSE |
| single:xgb_d4_cst0.3_n250 | 96.27 | 97.92 | 98.20 | 98.06 | 74/62, 0.35 | 95.25 | 85.27 | 94.22 | 95.1/96.5 | 398 | WORSE |
| single:svm_C3_g-8_clip2_base | 96.25 | 98.03 | 98.09 | 98.06 | 15/3, 0.01 | 94.62 | 82.89 | 92.91 | 95.6/94.7 |  | WORSE |
| soft_platt_Jrob[SVM+SVMmix1.0+HGB+HGBmix1.0] | 96.78 | 98.03 | 98.09 | 98.06 | 27/15, 0.09 | 95.53 | 87.60 | 94.10 | 95.3/95.6 |  | EQUIV |
| soft_platt_Jrob[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.77 | 98.06 | 98.06 | 98.06 | 36/24, 0.15 | 95.63 | 88.09 | 94.43 | 95.4/95.2 | 7206 | ADOPT |
| soft_platt[svm_C3_g-10_clip2_mix0.5+HGB] | 96.65 | 97.89 | 98.20 | 98.04 | 53/42, 0.30 | 95.42 | 86.29 | 94.21 | 95.5/95.6 |  | EQUIV |
| single:svm_C3_g-8_clip2_mix0.3 | 96.37 | 97.95 | 98.14 | 98.04 | 11/0, 0.00 | 95.02 | 85.76 | 93.50 | 95.7/94.6 |  | WORSE |
| stack_lr[svm_C1_g-9_clip2_mix0.5+HGB] | 96.77 | 98.00 | 98.09 | 98.04 | 54/43, 0.31 | 95.71 | 87.12 | 94.46 | 96.5/94.1 |  | EQUIV |
| soft_platt[SVM+xgb_d4_n500] | 96.77 | 98.00 | 98.09 | 98.04 | 35/24, 0.19 | 95.65 | 87.30 | 94.48 | 95.3/96.0 | 891 | EQUIV |
| soft_lrcal[SVM+HGB] | 96.98 | 98.03 | 98.06 | 98.04 | 39/28, 0.22 | 95.74 | 87.71 | 94.54 | 96.1/94.4 | 5527 | EQUIV |
| soft_lrcal[SVM+HGB+LR] | 96.98 | 98.03 | 98.06 | 98.04 | 39/28, 0.22 | 95.74 | 87.71 | 94.54 | 96.1/94.4 |  | EQUIV |
| single:xgb_d4_csn0.5_n250 | 96.15 | 97.84 | 98.22 | 98.03 | 75/65, 0.45 | 95.11 | 84.98 | 94.11 | 95.3/96.0 |  | WORSE |
| single:xgb_d4_n250 | 96.11 | 97.86 | 98.20 | 98.03 | 77/67, 0.45 | 95.09 | 84.37 | 94.08 | 95.5/96.0 | 405 | WORSE |
| soft_platt_Jrob[SVM+HGB+svm_C3_g-9_clip2_noise1.0] | 96.70 | 97.92 | 98.14 | 98.03 | 29/19, 0.19 | 95.57 | 87.79 | 94.33 | 95.8/95.0 |  | EQUIV |
| soft_platt[svm_C1_g-7.5_clip1.5_mix0.5+HGB] | 96.80 | 97.98 | 98.09 | 98.03 | 44/34, 0.31 | 95.58 | 87.07 | 94.37 | 95.6/95.3 |  | EQUIV |
| logsoft_platt[SVM+xgb_d4_n500] | 96.77 | 98.00 | 98.06 | 98.03 | 31/21, 0.21 | 95.64 | 87.48 | 94.41 | 95.5/95.7 | 891 | EQUIV |
| logsoft_platt[SVM+xgb_d3_n500] | 96.84 | 98.06 | 98.00 | 98.03 | 27/17, 0.17 | 95.60 | 87.35 | 94.32 | 95.7/95.5 |  | EQUIV |
| gate[SVM+xgb_d3_n500] | 96.73 | 98.06 | 98.00 | 98.03 | 22/12, 0.12 | 95.53 | 87.23 | 94.16 | 95.6/95.5 |  | EQUIV |
| soft_equal[SVM+xgb_d3_n500] | 96.73 | 98.06 | 98.00 | 98.03 | 22/12, 0.12 | 95.53 | 87.23 | 94.16 | 95.6/95.5 |  | EQUIV |
| soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 96.73 | 98.06 | 98.00 | 98.03 | 35/25, 0.24 | 95.68 | 88.07 | 94.45 | 95.4/95.4 | 1828 | ADOPT |
| stack_lr[svm_C3_g-10_clip2_mix0.5+HGB] | 96.69 | 97.84 | 98.20 | 98.02 | 57/48, 0.43 | 95.57 | 86.58 | 94.29 | 95.9/94.8 |  | EQUIV |
| single:xgb_d3_n500 | 96.24 | 97.86 | 98.17 | 98.02 | 76/67, 0.50 | 95.11 | 83.97 | 94.08 | 95.3/96.1 | 493 | WORSE |
| single:xgb_d4_lr0.1_n500 | 96.15 | 97.86 | 98.17 | 98.02 | 74/65, 0.50 | 95.12 | 84.06 | 94.14 | 95.1/96.3 |  | WORSE |
| single:xgb_d4_n500 | 96.22 | 97.92 | 98.11 | 98.02 | 72/63, 0.49 | 95.17 | 84.64 | 94.16 | 95.4/96.0 | 486 | WORSE |
| soft_platt[SVM+svm_C1_g-7.5_clip1.5_mix0.5+HGB] | 96.81 | 97.95 | 98.09 | 98.02 | 42/33, 0.36 | 95.60 | 87.12 | 94.42 | 95.5/95.3 |  | EQUIV |
| soft_platt[SVM+svm_C1_g-8_clip2_mix0.5+HGB] | 96.80 | 98.06 | 97.97 | 98.02 | 37/28, 0.32 | 95.57 | 86.90 | 94.34 | 95.5/95.5 |  | EQUIV |
| soft_platt_Jrob[SVM+xgb_d4_ss0.8_csn0.3_n250+svm_C3_g-8_clip2_noise1.0] | 96.66 | 98.06 | 97.97 | 98.02 | 25/16, 0.21 | 95.54 | 87.99 | 94.28 | 95.5/95.3 |  | ADOPT |
| single:xgb_d4_csl0.3_n250 | 96.17 | 97.84 | 98.17 | 98.00 | 79/71, 0.57 | 95.20 | 84.85 | 94.15 | 95.5/96.3 |  | WORSE |
| single:xgb_d6_n500 | 95.93 | 97.86 | 98.14 | 98.00 | 77/69, 0.56 | 95.10 | 84.29 | 94.00 | 95.3/96.6 |  | WORSE |
| single:hgb_final | 96.37 | 97.92 | 98.09 | 98.00 | 76/68, 0.56 | 95.22 | 85.08 | 94.14 | 95.1/95.6 | 4850 | WORSE |
| soft_platt_Jrob[SVM+xgb_d4_cst0.3_n250+svm_C3_g-8_clip2_noise1.0] | 96.70 | 97.92 | 98.09 | 98.00 | 37/29, 0.39 | 95.60 | 87.81 | 94.44 | 95.0/95.5 | 1581 | EQUIV |
| soft_platt_Jrob[SVM+xgb_d4_csn0.1_n250+svm_C3_g-8_clip2_noise1.0] | 96.64 | 98.03 | 97.97 | 98.00 | 25/17, 0.28 | 95.59 | 88.01 | 94.27 | 95.2/95.2 |  | ADOPT |
| stack_lr[SVM+svm_C1_g-7.5_clip1.5_mix0.5+HGB] | 96.98 | 98.17 | 97.84 | 98.00 | 41/33, 0.42 | 95.81 | 87.56 | 94.65 | 95.7/94.6 |  | EQUIV |
| rank[SVM+HGB+LR] | 96.48 | 97.75 | 98.22 | 97.99 | 65/58, 0.59 | 95.36 | 86.70 | 93.96 | 96.4/94.8 |  | EQUIV |
| single:xgb_d6_n250 | 95.91 | 97.81 | 98.17 | 97.99 | 78/71, 0.62 | 95.02 | 84.14 | 93.94 | 95.1/96.7 |  | WORSE |
| single:svm_C3_g-8_clip2_noise0.2 | 96.34 | 97.95 | 98.03 | 97.99 | 14/7, 0.19 | 94.80 | 84.91 | 93.70 | 95.5/94.6 |  | WORSE |
| soft_platt[svm_C3_g-8_clip2_mix1.0+HGB] | 96.74 | 98.00 | 97.95 | 97.97 | 38/32, 0.55 | 95.52 | 87.37 | 94.22 | 95.6/95.3 |  | EQUIV |
| single:xgb_d3_n250 | 96.14 | 97.75 | 98.17 | 97.96 | 80/75, 0.75 | 94.91 | 84.00 | 93.98 | 95.6/95.6 |  | WORSE |
| single:xgb_d4_lr0.1_n1000 | 96.22 | 97.84 | 98.09 | 97.96 | 67/62, 0.72 | 95.23 | 84.50 | 94.26 | 94.9/96.5 |  | WORSE |
| soft_platt[SVM+xgb_d3_n500] | 96.77 | 97.92 | 98.00 | 97.96 | 27/22, 0.57 | 95.54 | 87.09 | 94.27 | 95.5/95.4 |  | EQUIV |
| soft_platt[svm_C1_g-8_clip2_mix0.5+HGB] | 96.78 | 97.98 | 97.95 | 97.96 | 37/32, 0.63 | 95.53 | 86.88 | 94.30 | 95.4/95.3 |  | EQUIV |
| single:xgb_d4_ss0.8_n250 | 96.22 | 97.75 | 98.14 | 97.95 | 72/68, 0.80 | 95.17 | 84.56 | 94.08 | 95.0/96.2 |  | WORSE |
| rank[SVM+HGB] | 96.49 | 97.78 | 98.11 | 97.95 | 68/64, 0.79 | 95.45 | 87.03 | 94.09 | 96.2/94.7 | 5527 | EQUIV |
| single:xgb_lg7_n500 | 96.22 | 97.89 | 98.00 | 97.95 | 70/66, 0.80 | 95.12 | 84.56 | 94.13 | 95.4/95.7 |  | WORSE |
| gate_Jrob[SVM+hgb_final_noise1.0] | 96.44 | 97.92 | 97.97 | 97.95 | 11/7, 0.48 | 95.29 | 87.96 | 93.87 | 95.6/95.0 |  | ADOPT |
| gate[SVM+hgb_final_noise1.0] | 96.44 | 97.92 | 97.97 | 97.95 | 11/7, 0.48 | 95.29 | 87.96 | 93.87 | 95.6/95.0 |  | ADOPT |
| single:xgb_d4_csn0.3_n250 | 96.18 | 97.95 | 97.95 | 97.95 | 70/66, 0.80 | 95.17 | 85.12 | 94.14 | 95.0/96.1 |  | WORSE |
| single:xgb_d4_ss0.8_csn0.3_n250 | 96.28 | 97.98 | 97.92 | 97.95 | 70/66, 0.80 | 95.20 | 85.43 | 94.15 | 95.1/96.0 |  | WORSE |
| soft_equal[SVM+svm_C3_g-8_clip2_base] | 96.34 | 98.00 | 97.89 | 97.95 | 6/2, 0.29 | 94.92 | 85.84 | 93.32 | 95.4/94.8 |  | WORSE |
| single:xgb_d4_lam5_n250 | 96.10 | 97.78 | 98.09 | 97.93 | 76/73, 0.87 | 95.10 | 84.68 | 94.08 | 95.2/96.0 |  | WORSE |
| single:svm_C3_g-8_clip1.5_mix0.5 | 96.38 | 97.81 | 98.06 | 97.93 | 16/13, 0.71 | 95.09 | 86.97 | 93.56 | 95.6/94.7 |  | EQUIV |
| single:xgb_d4_csn0.1_n250 | 96.28 | 97.92 | 97.95 | 97.93 | 74/71, 0.87 | 95.23 | 85.75 | 94.20 | 95.2/96.0 |  | WORSE |
| single:svm_C5_g-8_clip2_mix0.5 | 96.33 | 98.06 | 97.81 | 97.93 | 15/12, 0.70 | 94.95 | 86.74 | 93.21 | 95.4/95.0 |  | EQUIV |
| single:xgb_lg15_n100 | 95.86 | 97.67 | 98.17 | 97.92 | 83/81, 0.94 | 94.69 | 83.26 | 93.71 | 94.8/96.5 |  | WORSE |
| soft_platt[svm_C1_g-9_clip2_mix0.5+HGB] | 96.67 | 97.78 | 98.06 | 97.92 | 45/43, 0.92 | 95.43 | 86.50 | 94.21 | 95.2/95.0 |  | EQUIV |
| single:xgb_lg31_n250 | 95.91 | 97.81 | 98.03 | 97.92 | 77/75, 0.94 | 94.95 | 84.05 | 93.93 | 95.2/96.5 |  | WORSE |
| single:svm_C5_g-9_clip2_mix0.5 | 96.31 | 97.86 | 97.97 | 97.92 | 12/10, 0.83 | 94.72 | 85.75 | 92.99 | 95.5/94.7 |  | WORSE |
| single:xgb_d4_lr0.3_n250 | 96.07 | 97.81 | 98.00 | 97.91 | 69/68, 1.00 | 95.07 | 84.47 | 94.05 | 95.2/96.1 |  | WORSE |
| soft_equal[SVM+HGB+LR] | 96.43 | 97.89 | 97.92 | 97.91 | 16/15, 1.00 | 95.17 | 86.47 | 93.67 | 95.6/94.7 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip1.5_mix0.5] | 96.40 | 97.92 | 97.89 | 97.91 | 4/3, 1.00 | 95.06 | 86.98 | 93.51 | 95.3/94.8 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-8_clip2_noise0.2] | 96.35 | 97.95 | 97.86 | 97.91 | 4/3, 1.00 | 94.91 | 86.14 | 93.54 | 95.3/94.8 |  | EQUIV |
| gate_Jrob[SVM+svm_C3_g-8_clip2_noise1.0] | 96.38 | 97.95 | 97.86 | 97.91 | 1/0, 1.00 | 95.03 | 87.04 | 93.47 | 95.6/94.6 |  | EQUIV |
| single:xgb_d4_lr0.05_n500 | 96.02 | 97.73 | 98.06 | 97.89 | 79/79, 1.00 | 94.87 | 84.51 | 93.83 | 95.2/95.9 |  | WORSE |
| soft_platt[SVM+hgb_final_noise1.0] | 96.45 | 97.81 | 97.97 | 97.89 | 16/16, 1.00 | 95.29 | 88.04 | 93.94 | 95.6/95.2 |  | ADOPT |
| single:svm_C3_g-8_clip2_mix0.5 | 96.39 | 97.92 | 97.86 | 97.89 | 0/0, 1.00 | 95.02 | 86.93 | 93.46 | 95.6/94.6 | 435 | EQUIV |
| gate[SVM+LR] | 96.39 | 97.92 | 97.86 | 97.89 | 0/0, 1.00 | 95.02 | 86.93 | 93.46 | 95.6/94.6 |  | EQUIV |
| gate[SVM+HGB+LR] | 96.43 | 97.92 | 97.86 | 97.89 | 2/2, 1.00 | 95.10 | 87.01 | 93.52 | 95.5/94.5 |  | EQUIV |
| gate_Jrob[SVM+svm_C3_g-9_clip2_noise1.0] | 96.39 | 97.92 | 97.86 | 97.89 | 0/0, 1.00 | 95.02 | 86.93 | 93.46 | 95.6/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_noise1.0] | 96.39 | 97.95 | 97.84 | 97.89 | 1/1, 1.00 | 95.03 | 87.04 | 93.45 | 95.6/94.6 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-8_clip2_mix0.3] | 96.35 | 97.95 | 97.84 | 97.89 | 1/1, 1.00 | 94.99 | 86.39 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_noise0.2] | 96.39 | 97.95 | 97.84 | 97.89 | 2/2, 1.00 | 94.95 | 86.63 | 93.51 | 95.4/94.7 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_mix0.3] | 96.39 | 97.95 | 97.84 | 97.89 | 1/1, 1.00 | 95.01 | 86.61 | 93.49 | 95.5/94.6 |  | EQUIV |
| soft_equal[SVM+svm_C5_g-8_clip2_mix0.5] | 96.33 | 97.98 | 97.81 | 97.89 | 9/9, 1.00 | 94.97 | 86.88 | 93.41 | 94.8/95.3 |  | EQUIV |
| single:xgb_d4_dart0.1 | 95.95 | 97.53 | 98.22 | 97.88 | 74/75, 1.00 | 94.79 | 84.01 | 93.72 | 95.1/95.7 |  | WORSE |
| single:xgb_d4_dart0.3 | 95.96 | 97.73 | 98.03 | 97.88 | 75/76, 1.00 | 94.80 | 84.25 | 93.69 | 94.9/95.9 |  | WORSE |
| single:xgb_lg31_n500 | 96.02 | 97.75 | 98.00 | 97.88 | 73/74, 1.00 | 95.01 | 84.17 | 94.04 | 95.2/96.3 |  | WORSE |
| single:xgb_lg4_n500 | 96.06 | 97.78 | 97.97 | 97.88 | 77/78, 1.00 | 94.91 | 84.05 | 93.85 | 94.8/95.7 |  | WORSE |
| single:xgb_d4_mcw5_n250 | 96.06 | 97.78 | 97.97 | 97.88 | 72/73, 1.00 | 94.94 | 84.04 | 93.98 | 95.2/95.6 |  | WORSE |
| single:xgb_d4_ss0.5_n250 | 96.21 | 97.81 | 97.95 | 97.88 | 64/65, 1.00 | 95.10 | 85.19 | 94.07 | 95.0/95.8 |  | WORSE |
| cal_single:svm_platt | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.98 | 93.47 | 95.5/94.6 | 462 | EQUIV |
| soft_platt[SVM+LR] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 87.01 | 93.46 | 95.5/94.6 |  | EQUIV |
| logsoft_platt[SVM+LR] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 94.99 | 86.99 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_platt_cleanOOF[SVM+LR] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.01 | 86.95 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-10_clip2_mix0.5] | 96.40 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.96 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-9_clip2_mix0.5] | 96.40 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.03 | 87.01 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-7_clip2_mix0.5] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.98 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C5_g-8_clip2_mix0.5] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.98 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip3_mix0.5] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.01 | 86.98 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C1_g-7.5_clip1.5_mix0.5] | 96.43 | 97.92 | 97.84 | 97.88 | 5/6, 1.00 | 95.08 | 87.01 | 93.62 | 95.1/94.8 |  | EQUIV |
| soft_platt[SVM+svm_C5_g-9_clip2_mix0.5] | 96.41 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.03 | 87.01 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C1_g-9_clip2_mix0.5] | 96.40 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 87.01 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_base] | 96.39 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.01 | 86.79 | 93.44 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-8_clip2_mix1.0] | 96.39 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.03 | 86.98 | 93.45 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+svm_C3_g-9_clip2_noise1.0] | 96.39 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.03 | 86.99 | 93.46 | 95.5/94.6 |  | EQUIV |
| soft_equal[SVM+lapsvm_C3_g-10_clip2] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.98 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+lapsvm_C3_g-9_clip2] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 87.01 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_platt[SVM+lapsvm_C3_g-10_clip2] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 87.01 | 93.47 | 95.5/94.6 |  | EQUIV |
| soft_equal[SVM+lapsvm_C3_g-9_clip2] | 96.38 | 97.92 | 97.84 | 97.88 | 0/1, 1.00 | 95.02 | 86.98 | 93.47 | 95.5/94.6 |  | EQUIV |
| single:xgb_d4_lr0.3_n100 | 95.88 | 97.75 | 97.97 | 97.86 | 75/77, 0.94 | 94.79 | 83.89 | 93.79 | 95.1/96.1 |  | WORSE |
| soft_equal[SVM+svm_C3_g-8_clip1.5_mix0.5] | 96.37 | 97.84 | 97.89 | 97.86 | 7/9, 0.80 | 95.05 | 87.02 | 93.52 | 95.2/95.0 |  | EQUIV |
| vote[SVM+HGB+LR] |  | 97.86 | 97.86 | 97.86 | 20/22, 0.88 | 95.13 | 86.40 | 93.60 | 95.3/94.5 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-9_clip2_mix0.5] | 96.31 | 97.86 | 97.86 | 97.86 | 5/7, 0.77 | 94.95 | 86.66 | 93.36 | 95.1/94.9 |  | EQUIV |
| soft_equal[SVM+svm_C5_g-9_clip2_mix0.5] | 96.34 | 97.89 | 97.84 | 97.86 | 4/6, 0.75 | 94.93 | 86.47 | 93.29 | 95.2/94.8 |  | EQUIV |
| gate[SVM+svm_C3_g-9_clip2_noise1.0] | 96.39 | 97.92 | 97.81 | 97.86 | 0/2, 0.50 | 95.01 | 86.93 | 93.45 | 95.4/94.6 |  | EQUIV |
| gate[SVM+svm_C3_g-8_clip2_noise1.0] | 96.39 | 97.92 | 97.81 | 97.86 | 0/2, 0.50 | 95.01 | 86.93 | 93.44 | 95.4/94.6 |  | EQUIV |
| single:svm_C3_g-9_clip2_mix0.5 | 96.27 | 97.73 | 97.97 | 97.85 | 13/16, 0.71 | 94.79 | 86.05 | 93.17 | 95.4/94.4 | 396 | EQUIV |
| single:xgb_lg7_n250 | 96.13 | 97.67 | 98.00 | 97.84 | 73/77, 0.81 | 94.89 | 84.49 | 93.89 | 94.8/95.6 |  | WORSE |
| stack_lr[SVM+hgb_final_noise1.0] | 96.73 | 97.89 | 97.78 | 97.84 | 29/33, 0.70 | 95.54 | 88.48 | 94.30 | 95.6/94.2 |  | ADOPT |
| single:xgb_d4_lam20_n250 | 96.04 | 97.81 | 97.84 | 97.82 | 70/75, 0.74 | 94.92 | 84.67 | 93.94 | 95.0/95.9 |  | WORSE |
| soft_equal[SVM+svm_C3_g-7_clip2_mix0.5] | 96.29 | 97.89 | 97.75 | 97.82 | 5/10, 0.30 | 94.90 | 86.34 | 93.43 | 94.8/95.0 |  | EQUIV |
| single:xgb_d4_alpha1_n250 | 95.98 | 97.61 | 98.00 | 97.81 | 69/75, 0.68 | 94.87 | 84.20 | 93.86 | 95.2/96.0 |  | WORSE |
| single:xgb_d5_n100 | 95.80 | 97.39 | 98.20 | 97.79 | 74/81, 0.63 | 94.68 | 84.05 | 93.62 | 94.7/96.0 |  | WORSE |
| single:xgb_d4_lr0.1_n250 | 95.95 | 97.59 | 98.00 | 97.79 | 75/82, 0.63 | 94.80 | 84.04 | 93.73 | 94.8/95.9 |  | WORSE |
| single:xgb_d4_mcw20_n250 | 95.92 | 97.61 | 97.97 | 97.79 | 68/75, 0.62 | 94.86 | 83.62 | 93.78 | 94.8/96.4 |  | WORSE |
| soft_equal[SVM+svm_C1_g-7.5_clip1.5_mix0.5] | 96.38 | 97.73 | 97.84 | 97.78 | 7/15, 0.13 | 95.04 | 87.09 | 93.64 | 94.7/95.0 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-8_clip3_mix0.5] | 96.27 | 97.75 | 97.81 | 97.78 | 0/8, 0.01 | 94.82 | 86.53 | 93.31 | 95.2/94.6 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-8_clip2_mix1.0] | 96.27 | 97.84 | 97.72 | 97.78 | 3/11, 0.06 | 94.93 | 87.03 | 93.29 | 95.1/94.7 |  | EQUIV |
| single:xgb_d6_n100 | 95.69 | 97.42 | 98.11 | 97.77 | 83/92, 0.55 | 94.65 | 83.65 | 93.54 | 94.7/96.4 |  | WORSE |
| single:xgb_d4_bin32_n100 | 95.85 | 97.50 | 98.03 | 97.77 | 78/87, 0.53 | 94.58 | 84.21 | 93.55 | 94.9/95.7 |  | WORSE |
| stack_lr[SVM+LR] | 96.49 | 97.59 | 97.95 | 97.77 | 20/29, 0.25 | 95.14 | 87.48 | 93.63 | 96.4/92.7 |  | EQUIV |
| soft_equal[SVM+bag7] | 96.30 | 97.78 | 97.75 | 97.77 | 5/14, 0.06 | 94.91 | 86.74 | 93.42 | 94.9/94.8 |  | EQUIV |
| single:svm_C1_g-7.5_clip1.5_mix0.5 | 96.42 | 97.59 | 97.92 | 97.75 | 13/23, 0.13 | 95.08 | 87.26 | 93.77 | 94.9/94.4 |  | EQUIV |
| stack_lr[SVM+svm_C3_g-9_clip2_noise1.0] | 96.41 | 97.64 | 97.86 | 97.75 | 17/27, 0.17 | 95.12 | 87.98 | 93.67 | 95.6/93.7 |  | ADOPT |
| stack_lr[SVM+svm_C3_g-8_clip2_noise1.0] | 96.39 | 97.67 | 97.84 | 97.75 | 18/28, 0.18 | 95.09 | 88.00 | 93.62 | 95.8/93.7 |  | ADOPT |
| vote[bag7] |  | 97.78 | 97.72 | 97.75 | 5/15, 0.04 | 94.88 | 86.62 | 93.35 | 95.0/94.7 |  | EQUIV |
| soft_equal[SVM+svm_C1_g-8_clip2_mix0.5] | 96.35 | 97.81 | 97.70 | 97.75 | 4/14, 0.03 | 94.97 | 87.12 | 93.54 | 94.4/94.9 |  | EQUIV |
| soft_platt[SVM+svm_C1_g-8_clip2_mix0.5] | 96.41 | 97.92 | 97.59 | 97.75 | 3/13, 0.02 | 95.01 | 86.96 | 93.53 | 94.9/94.4 |  | EQUIV |
| single:xgb_d4_lam5_n100 | 95.79 | 97.56 | 97.92 | 97.74 | 74/85, 0.43 | 94.59 | 83.59 | 93.61 | 94.9/95.8 |  | WORSE |
| single:xgb_d4_csl0.3_n100 | 95.90 | 97.56 | 97.92 | 97.74 | 77/88, 0.44 | 94.76 | 84.18 | 93.66 | 95.0/95.7 |  | WORSE |
| soft_equal[SVM+LR] | 96.03 | 97.78 | 97.70 | 97.74 | 5/16, 0.03 | 94.34 | 85.21 | 92.78 | 95.3/94.7 |  | WORSE |
| soft_equal[bag7] | 96.26 | 97.78 | 97.70 | 97.74 | 5/16, 0.03 | 94.88 | 86.66 | 93.34 | 94.9/94.7 |  | EQUIV |
| single:xgb_d4_cst0.3_n100 | 95.97 | 97.45 | 98.00 | 97.73 | 75/87, 0.39 | 94.86 | 84.87 | 93.73 | 94.5/95.6 |  | WORSE |
| single:xgb_d4_n100 | 95.75 | 97.53 | 97.92 | 97.73 | 79/91, 0.40 | 94.58 | 83.74 | 93.53 | 94.7/95.8 |  | WORSE |
| single:xgb_d4_csl0.5_n100 | 95.82 | 97.59 | 97.86 | 97.73 | 77/89, 0.39 | 94.68 | 84.04 | 93.63 | 94.6/95.8 |  | WORSE |
| single:xgb_d4_bin64_n100 | 95.75 | 97.45 | 97.97 | 97.71 | 76/89, 0.35 | 94.60 | 84.13 | 93.56 | 94.5/95.8 |  | WORSE |
| cal_single:svm_lrcal | 96.61 | 97.59 | 97.84 | 97.71 | 18/31, 0.09 | 95.11 | 87.77 | 93.55 | 96.1/93.0 | 462 | EQUIV |
| soft_lrcal[SVM+LR] | 96.61 | 97.59 | 97.84 | 97.71 | 18/31, 0.09 | 95.09 | 87.57 | 93.55 | 96.1/93.0 |  | EQUIV |
| single:svm_C3_g-8_clip3_mix0.5 | 96.17 | 97.73 | 97.70 | 97.71 | 2/15, 0.00 | 94.53 | 86.09 | 93.01 | 95.2/94.5 |  | WORSE |
| single:svm_C3_g-8_clip2_mix1.0 | 96.24 | 97.78 | 97.64 | 97.71 | 5/18, 0.01 | 94.80 | 87.09 | 93.05 | 95.2/94.4 |  | EQUIV |
| single:xgb_d4_alpha1_n100 | 95.72 | 97.42 | 97.97 | 97.70 | 73/87, 0.30 | 94.51 | 83.64 | 93.46 | 94.7/96.0 |  | WORSE |
| single:xgb_d4_ss0.8_n100 | 95.88 | 97.42 | 97.97 | 97.70 | 72/86, 0.30 | 94.66 | 83.68 | 93.60 | 94.7/95.7 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag2 | 96.00 | 97.61 | 97.78 | 97.70 | 18/32, 0.07 | 94.73 | 86.49 | 93.13 | 94.9/94.6 |  | EQUIV |
| soft_equal[SVM+svm_C3_g-10_clip2_mix0.5] | 96.22 | 97.67 | 97.72 | 97.70 | 8/22, 0.02 | 94.82 | 86.67 | 93.27 | 94.0/95.0 |  | EQUIV |
| single:xgb_d4_ss0.5_n100 | 95.77 | 97.67 | 97.72 | 97.70 | 71/85, 0.30 | 94.66 | 84.50 | 93.55 | 95.0/95.5 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag4 | 96.12 | 97.64 | 97.72 | 97.68 | 15/30, 0.04 | 94.70 | 86.44 | 93.04 | 94.4/94.4 |  | WORSE |
| single:xgb_d2_n500 | 95.93 | 97.70 | 97.67 | 97.68 | 68/83, 0.26 | 94.80 | 83.66 | 93.69 | 94.7/95.0 |  | WORSE |
| single:lapsvm_C3_g-9_clip2 | 96.30 | 97.84 | 97.53 | 97.68 | 45/60, 0.17 | 95.06 | 85.99 | 93.58 | 94.6/94.8 |  | EQUIV |
| single:xgb_d4_gam0.5_n250 | 95.65 | 97.36 | 97.97 | 97.67 | 77/93, 0.25 | 94.40 | 83.10 | 93.29 | 94.8/95.7 |  | WORSE |
| single:xgb_d4_gam0.5_n100 | 95.65 | 97.39 | 97.95 | 97.67 | 76/92, 0.25 | 94.35 | 83.03 | 93.27 | 94.8/95.7 |  | WORSE |
| single:xgb_d8_n500 | 95.87 | 97.45 | 97.89 | 97.67 | 75/91, 0.24 | 94.77 | 83.79 | 93.78 | 94.7/96.2 |  | WORSE |
| single:xgb_d4_lam20_n100 | 95.77 | 97.45 | 97.86 | 97.66 | 70/87, 0.20 | 94.41 | 83.34 | 93.43 | 94.6/95.7 |  | WORSE |
| single:xgb_d4_csn0.3_n100 | 95.85 | 97.48 | 97.84 | 97.66 | 71/88, 0.20 | 94.68 | 84.35 | 93.57 | 94.2/95.7 |  | WORSE |
| soft_equal[SVM+svm_C1_g-9_clip2_mix0.5] | 96.21 | 97.64 | 97.67 | 97.66 | 8/25, 0.01 | 94.86 | 86.93 | 93.40 | 93.6/95.1 |  | EQUIV |
| stack_lr_cleanOOF[SVM+LR] |  | 97.73 | 97.59 | 97.66 | 15/32, 0.02 | 93.98 | 82.18 | 92.71 | 95.2/94.2 |  | WORSE |
| single:xgb_d8_n250 | 95.72 | 97.42 | 97.86 | 97.64 | 76/94, 0.19 | 94.64 | 83.56 | 93.60 | 94.4/96.2 |  | WORSE |
| single:xgb_d4_csn0.5_n100 | 95.89 | 97.42 | 97.86 | 97.64 | 75/93, 0.19 | 94.59 | 84.36 | 93.61 | 94.3/95.6 |  | WORSE |
| single:svm_C3_g-7_clip2_mix0.5 | 95.93 | 97.67 | 97.61 | 97.64 | 13/31, 0.01 | 94.39 | 82.07 | 93.28 | 94.9/94.7 | 506 | WORSE |
| single:xgb_d4_cst0.5_n100 | 95.84 | 97.31 | 97.95 | 97.63 | 75/94, 0.17 | 94.74 | 84.46 | 93.72 | 94.2/95.4 |  | WORSE |
| single:xgb_d4_mcw50_n250 | 95.74 | 97.45 | 97.81 | 97.63 | 67/86, 0.14 | 94.56 | 82.74 | 93.48 | 94.4/96.0 |  | WORSE |
| single:svm_C3_g-8_clip2_noise1.0 | 95.91 | 97.59 | 97.67 | 97.63 | 16/35, 0.01 | 94.49 | 87.70 | 93.29 | 94.8/93.8 | 465 | WORSE |
| single:svm_C1_g-8_clip2_mix0.5 | 96.41 | 97.61 | 97.64 | 97.63 | 5/24, 0.00 | 94.94 | 87.06 | 93.55 | 94.6/94.0 |  | EQUIV |
| single:xgb_d4_mcw20_n100 | 95.66 | 97.34 | 97.89 | 97.61 | 69/89, 0.13 | 94.50 | 83.11 | 93.38 | 94.4/95.9 |  | WORSE |
| single:xgb_lg4_n250 | 95.82 | 97.48 | 97.72 | 97.60 | 76/97, 0.13 | 94.58 | 83.57 | 93.42 | 94.4/95.1 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag1 | 95.97 | 97.56 | 97.64 | 97.60 | 14/35, 0.00 | 94.76 | 86.64 | 93.14 | 94.6/94.4 |  | EQUIV |
| single:svm_C3_g-8_clip2_mix0.5_bag6 | 96.18 | 97.61 | 97.59 | 97.60 | 12/33, 0.00 | 94.75 | 86.77 | 93.13 | 94.7/94.3 |  | EQUIV |
| single:xgb_d4_ss0.8_csn0.3_n100 | 95.93 | 97.61 | 97.59 | 97.60 | 70/91, 0.12 | 94.72 | 84.40 | 93.71 | 94.5/95.6 |  | WORSE |
| single:xgb_lg31_n100 | 95.63 | 97.36 | 97.81 | 97.59 | 75/97, 0.11 | 94.56 | 83.34 | 93.54 | 94.6/95.7 |  | WORSE |
| single:xgb_d4_mcw5_n100 | 95.73 | 97.42 | 97.75 | 97.59 | 74/96, 0.11 | 94.53 | 83.63 | 93.48 | 94.4/95.2 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag5 | 96.00 | 97.56 | 97.61 | 97.59 | 13/35, 0.00 | 94.75 | 86.42 | 93.22 | 95.2/94.4 |  | WORSE |
| single:xgb_d4_csn0.1_n100 | 95.80 | 97.36 | 97.75 | 97.56 | 70/94, 0.07 | 94.77 | 84.47 | 93.63 | 94.6/95.3 |  | WORSE |
| single:svm_C3_g-10_clip2_mix0.5 | 96.05 | 97.39 | 97.72 | 97.56 | 18/42, 0.00 | 94.38 | 85.34 | 92.76 | 94.7/93.7 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag0 | 96.00 | 97.53 | 97.56 | 97.54 | 9/34, 0.00 | 94.68 | 86.10 | 93.09 | 94.1/94.5 |  | WORSE |
| single:xgb_lg7_n100 | 95.68 | 97.31 | 97.75 | 97.53 | 74/100, 0.06 | 94.29 | 82.90 | 93.27 | 94.9/95.0 |  | WORSE |
| single:xgb_d8_n100 | 95.36 | 97.28 | 97.72 | 97.50 | 77/105, 0.04 | 94.26 | 82.69 | 93.26 | 94.2/96.1 |  | WORSE |
| single:svm_C1_g-9_clip2_mix0.5 | 96.19 | 97.23 | 97.72 | 97.48 | 18/48, 0.00 | 94.65 | 86.73 | 93.27 | 94.0/93.5 |  | WORSE |
| single:svm_C3_g-8_clip2_mix0.5_bag3 | 96.11 | 97.39 | 97.53 | 97.46 | 12/43, 0.00 | 94.57 | 86.54 | 93.11 | 94.4/94.4 |  | WORSE |
| single:xgb_d2_n250 | 95.84 | 97.25 | 97.64 | 97.45 | 64/96, 0.01 | 94.46 | 83.34 | 93.40 | 94.3/94.9 |  | WORSE |
| single:lapsvm_C3_g-10_clip2 | 96.10 | 97.48 | 97.42 | 97.45 | 40/72, 0.00 | 94.82 | 85.58 | 93.39 | 94.0/94.3 |  | WORSE |
| single:xgb_d4_lr0.3_n50 | 95.39 | 97.25 | 97.61 | 97.43 | 70/103, 0.01 | 94.12 | 82.55 | 93.11 | 94.4/95.8 |  | WORSE |
| single:hgb_final_noise1.0 | 95.77 | 97.45 | 97.39 | 97.42 | 59/93, 0.01 | 94.53 | 86.92 | 93.26 | 94.0/95.1 | 4960 | WORSE |
| single:xgb_d4_mcw50_n100 | 95.48 | 97.12 | 97.67 | 97.39 | 66/102, 0.01 | 94.21 | 82.11 | 93.12 | 94.1/95.3 |  | WORSE |
| single:xgb_d3_n100 | 95.58 | 97.06 | 97.59 | 97.32 | 71/112, 0.00 | 94.20 | 82.97 | 93.18 | 94.4/95.0 |  | WORSE |
| single:svm_C3_g-9_clip2_noise1.0 | 95.64 | 97.09 | 97.53 | 97.31 | 19/61, 0.00 | 94.27 | 87.32 | 93.33 | 93.6/93.5 |  | WORSE |
| single:xgb_d4_gam2_n250 | 95.05 | 96.89 | 97.61 | 97.25 | 73/119, 0.00 | 93.85 | 82.10 | 92.86 | 94.2/95.0 |  | WORSE |
| single:xgb_d4_gam2_n100 | 95.04 | 96.89 | 97.61 | 97.25 | 73/119, 0.00 | 93.84 | 82.07 | 92.86 | 94.2/95.0 |  | WORSE |
| single:xgb_d4_lr0.05_n250 | 95.45 | 97.00 | 97.48 | 97.24 | 70/117, 0.00 | 94.12 | 82.85 | 93.09 | 93.9/95.1 |  | WORSE |
| single:xgb_d4_lr0.1_n100 | 95.09 | 96.78 | 97.59 | 97.18 | 75/126, 0.00 | 93.72 | 81.55 | 92.57 | 93.3/95.7 |  | WORSE |
| rank[SVM+LR] | 95.61 | 97.17 | 97.09 | 97.13 | 19/74, 0.00 | 94.45 | 86.76 | 93.13 | 96.5/92.3 |  | WORSE |
| single:xgb_lg4_n100 | 95.07 | 96.59 | 97.28 | 96.93 | 70/139, 0.00 | 93.70 | 81.48 | 92.60 | 92.7/94.5 |  | WORSE |
| single:xgb_d2_n100 | 94.86 | 96.28 | 96.86 | 96.57 | 64/159, 0.00 | 93.40 | 81.77 | 92.35 | 92.4/93.9 |  | WORSE |
| single:lr_C1_clip2 | 94.30 | 96.67 | 96.37 | 96.52 | 28/127, 0.00 | 92.03 | 79.77 | 90.22 | 93.2/93.2 | 314 | WORSE |
| single:xgb_gblinear_lam0 | 92.48 | 96.28 | 96.50 | 96.39 | 37/145, 0.00 | 88.73 | 60.54 | 87.97 | 93.5/93.0 |  | WORSE |
| single:xgb_d4_lr0.05_n100 | 93.40 | 95.42 | 95.95 | 95.69 | 71/230, 0.00 | 91.81 | 78.76 | 90.86 | 89.7/94.6 |  | WORSE |
| single:xgb_gblinear_lam1 | 90.60 | 91.68 | 92.48 | 92.08 | 46/465, 0.00 | 89.26 | 79.19 | 89.02 | 83.3/94.4 |  | WORSE |

