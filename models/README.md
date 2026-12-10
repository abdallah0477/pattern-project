# Saved models (T3 ensemble study)

## Deployable final models (fitted on ALL labelled data, devices A + B) — use these

Written by `research/t3_ensemble/final_fit.py` (latency re-measured by `final_latency.py`). Members are fitted
on all 7,209 A+B rows + augmentation (seed 2468); the combiner (Platt calibrators + Jrob soft-vote weights, or
the stacking LR) is fitted on inner stratified (class × device) 5-fold OOF over the original A+B rows, clean +
13 stress scenarios, augmentation inside inner-train folds only — the same protocol as the study. There is no
unseen device left, so these files have **no test accuracy of their own**: the expected performance is the
leave-one-device-out study result of the same configuration (columns below, 3 outer seeds × 10 stress seeds).
`predict_row` (one raw 561-vector, single-row path) was checked equal to batch `predict` on 2,000 raw rows
(clean A/B + stressed rows incl. NaN cells).

**Recommended**: `final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib` (passes the
pre-registered ADOPT rule on 3/3 seeds and is the cheapest of the configurations that do). For the best clean / held-out accuracy at lower cost:
`final_stack_lr_SVM+XGB.joblib` (EQUIV). Single-model baseline: `final_svm_ref.joblib`.

Latency note: the A+B SVM has ~2× the support vectors of a one-device fold (10.6k vs 5.2k), so its row
latency is ~2× the study's (which also used a float32 kernel). Rebuilding the SVM scorer with
`FastSVC(svc, dtype=np.float32)` gives identical labels on 2,000 rows at ~0.7 ms instead of 1.4 ms.

| file | study config | study clean | stress mean | p5 | held-out | verdicts vs SVM | inner-OOF J (A+B) | latency µs (1 thread) | predict_row == predict |
|---|---|---|---|---|---|---|---|---|---|
| `final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib` | soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | 97.98 | 95.55 | 87.94 | 94.28 | ADOPT,ADOPT,ADOPT | 96.26 | 4027 | 100% |
| `final_stack_lr_SVM+XGB.joblib` | stack_lr[SVM+xgb_d4_n500] | 98.16 | 95.90 | 87.24 | 94.74 | EQUIV,EQUIV,EQUIV | 96.46 | 2160 | 100% |
| `final_svm_ref.joblib` | single:svm_C3_g-8_clip2_mix0.5 | 97.91 | 95.03 | 86.80 | 93.52 | reference | 95.90 | 1407 | 100% |

## Per-fold models (outer seed 0; used to reproduce the study's predictions)

> **Pruned (2026-12-10):** the per-fold `.joblib` files were deleted to save ~0.9 GB. Their JSON records (config, combiner state, metrics) are kept in `per_fold_records/`. To recreate a joblib, run `research/t3_ensemble/save_models.py` (it refits; the score cache was pruned too).

Written by `research/t3_ensemble/save_models.py`. One joblib per configuration per outer fold, outer seed 0;
each has a JSON sidecar (config, member specs, seeds, training data, combiner state, metrics, latency).
Load: `sys.path += ['research/t3_ensemble', 'research/t3_models']; m = joblib.load(path); m.predict(X_raw)`
(X_raw = raw (n, 561) features; `predict_row(x)` for one row). Study metrics are the mean over 3 outer seeds
× 10 stress seeds of the configuration (both directions); 'fold clean' is this file's own test-device accuracy.
'reproduces' = agreement of this refitted object with the study's cached predictions on the clean test device.

**Recommended** (pre-registered rule, ADOPT on 3/3 seeds vs the SVM): `soft_platt_Jrob_SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_{AB,BA}.joblib` (1.8 ms/row). Best single model: `svm_C3_g-8_clip2_mix0.5_{AB,BA}.joblib`. Best XGB: `xgb_d4_n500_{AB,BA}.joblib`. See `research/t3_ensemble/results/SUMMARY.md`.

| file | config | fold | fold clean | study clean | stress mean | p5 | held-out | latency µs | reproduces |
|---|---|---|---|---|---|---|---|---|---|
| `gate_SVM+HGB_AB.joblib` | gate[SVM+HGB] | A->B | 98.20 | 98.16 | 95.60 | 87.16 | 94.24 | 5527 | 100.00% |
| `gate_SVM+HGB_BA.joblib` | gate[SVM+HGB] | B->A | 98.14 | 98.16 | 95.60 | 87.16 | 94.24 | 5527 | 100.00% |
| `hgb_final_AB.joblib` | single:hgb_final | A->B | 97.92 | 97.97 | 95.23 | 84.78 | 94.05 | 4965 | 100.00% |
| `hgb_final_BA.joblib` | single:hgb_final | B->A | 98.09 | 97.97 | 95.23 | 84.78 | 94.05 | 4965 | 100.00% |
| `soft_platt_Jrob_SVM+HGB+hgb_final_noise1.0_AB.joblib` | soft_platt_Jrob[SVM+HGB+hgb_final_noise1.0] | A->B | 98.06 | 98.10 | 95.60 | 87.80 | 94.30 |  | 100.00% |
| `soft_platt_Jrob_SVM+HGB+hgb_final_noise1.0_BA.joblib` | soft_platt_Jrob[SVM+HGB+hgb_final_noise1.0] | B->A | 98.14 | 98.10 | 95.60 | 87.80 | 94.30 |  | 100.00% |
| `soft_platt_Jrob_SVM+HGB+svm_C3_g-8_clip2_noise1.0_AB.joblib` | soft_platt_Jrob[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | A->B | 98.17 | 98.09 | 95.59 | 87.80 | 94.29 | 6504 | 100.00% |
| `soft_platt_Jrob_SVM+HGB+svm_C3_g-8_clip2_noise1.0_BA.joblib` | soft_platt_Jrob[SVM+HGB+svm_C3_g-8_clip2_noise1.0] | B->A | 98.06 | 98.09 | 95.59 | 87.80 | 94.29 | 6504 | 100.00% |
| `soft_platt_Jrob_SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_AB.joblib` | soft_platt_Jrob[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | A->B | 98.06 | 98.03 | 95.59 | 87.90 | 94.30 | 7206 | 100.00% |
| `soft_platt_Jrob_SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_BA.joblib` | soft_platt_Jrob[SVM+HGB+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | B->A | 98.06 | 98.03 | 95.59 | 87.90 | 94.30 | 7206 | 100.00% |
| `soft_platt_Jrob_SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_AB.joblib` | soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | A->B | 98.06 | 97.98 | 95.55 | 87.94 | 94.28 | 1828 | 100.00% |
| `soft_platt_Jrob_SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_BA.joblib` | soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0] | B->A | 98.00 | 97.98 | 95.55 | 87.94 | 94.28 | 1828 | 100.00% |
| `soft_platt_SVM+HGB_AB.joblib` | soft_platt[SVM+HGB] | A->B | 98.09 | 98.14 | 95.61 | 87.02 | 94.29 | 5527 | 100.00% |
| `soft_platt_SVM+HGB_BA.joblib` | soft_platt[SVM+HGB] | B->A | 98.14 | 98.14 | 95.61 | 87.02 | 94.29 | 5527 | 100.00% |
| `stack_lr_SVM+HGB+LR_AB.joblib` | stack_lr[SVM+HGB+LR] | A->B | 98.28 | 98.20 | 95.89 | 87.31 | 94.66 |  | 100.00% |
| `stack_lr_SVM+HGB+LR_BA.joblib` | stack_lr[SVM+HGB+LR] | B->A | 98.22 | 98.20 | 95.89 | 87.31 | 94.66 |  | 100.00% |
| `stack_lr_SVM+HGB_AB.joblib` | stack_lr[SVM+HGB] | A->B | 98.11 | 98.17 | 95.84 | 87.24 | 94.59 | 5527 | 100.00% |
| `stack_lr_SVM+HGB_BA.joblib` | stack_lr[SVM+HGB] | B->A | 98.14 | 98.17 | 95.84 | 87.24 | 94.59 | 5527 | 100.00% |
| `stack_lr_SVM+xgb_d4_n500_AB.joblib` | stack_lr[SVM+xgb_d4_n500] | A->B | 98.20 | 98.16 | 95.90 | 87.24 | 94.74 | 891 | 100.00% |
| `stack_lr_SVM+xgb_d4_n500_BA.joblib` | stack_lr[SVM+xgb_d4_n500] | B->A | 98.09 | 98.16 | 95.90 | 87.24 | 94.74 | 891 | 100.00% |
| `svm_C3_g-8_clip2_mix0.5_AB.joblib` | single:svm_C3_g-8_clip2_mix0.5 | A->B | 97.92 | 97.91 | 95.03 | 86.80 | 93.52 | 462 | 100.00% |
| `svm_C3_g-8_clip2_mix0.5_BA.joblib` | single:svm_C3_g-8_clip2_mix0.5 | B->A | 97.86 | 97.91 | 95.03 | 86.80 | 93.52 | 462 | 100.00% |
| `svm_C3_g-8_clip2_noise1.0_AB.joblib` | single:svm_C3_g-8_clip2_noise1.0 | A->B | 97.59 | 97.61 | 94.62 | 87.68 | 93.18 | 519 | 100.00% |
| `svm_C3_g-8_clip2_noise1.0_BA.joblib` | single:svm_C3_g-8_clip2_noise1.0 | B->A | 97.67 | 97.61 | 94.62 | 87.68 | 93.18 | 519 | 100.00% |
| `xgb_d4_n500_AB.joblib` | single:xgb_d4_n500 | A->B | 97.92 | 97.98 | 95.19 | 84.29 | 94.03 | 532 | 100.00% |
| `xgb_d4_n500_BA.joblib` | single:xgb_d4_n500 | B->A | 98.11 | 97.98 | 95.19 | 84.29 | 94.03 | 532 | 100.00% |
