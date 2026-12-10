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
