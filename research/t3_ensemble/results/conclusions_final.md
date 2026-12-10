Final verdict (3 outer seeds x 10 stress seeds; rule vs SVM_REF of the same seed)

* Best single model remains the clipped RBF-SVM (C 2^3, gamma 2^-8, clip +-2, mix0.5): 97.91 +- 0.04 clean,
  stress mean 95.03, p5 86.80, held-out 93.52, 0.46 ms/row.
* Best XGB (depth 4, lr 0.2, 500 trees): 97.98 +- 0.06 / 95.19 / 84.29 / 94.03, 0.53 ms -> WORSE (p5 -2.5).
* HGB finalist: 97.97 +- 0.08 / 95.23 / 84.78 / 94.05, 4.96 ms -> WORSE (p5 -2.0).
* Best ensemble under the pre-registered rule: soft_platt_Jrob[SVM + XGB + SVM(noise 1.0)]:
  97.98 +- 0.04 / 95.55 / 87.94 +- 0.28 / 94.28, 1.83 ms -> ADOPT on 3/3 seeds (p5 +1.14, threshold +1).
  Adding HGB (98.03 / 95.59 / 87.90 / 94.30) is also ADOPT but costs 7.2 ms for no extra gain.
* Best ensemble for clean / held-out accuracy: stack_lr[SVM+HGB+XGB] 98.17 +- 0.01 / 95.94 / 87.29 / 94.78 -> EQUIV
  (clean gain significant on 2/3 seeds); the HGB-free stack_lr[SVM+XGB] is as good (98.16 +- 0.04 / 95.90 / 87.24 /
  94.74) at 0.89 ms/row.
* Honest reading: the ensemble gains are small (clean +0.1 to +0.3, p5 +0.5 to +1.1, held-out +0.8 to +1.3) and
  the ADOPT margin is thin; many configurations were screened on the same two devices. Sit vs Stand remains ~95%
  of all errors for every model.
* Highest clean accuracy found: stack_lr[SVM + SVM(gamma 2^-7) + SVM(gamma 2^-9) + HGB + XGB] 98.23 +- 0.02 (McNemar
  p <= 0.025 on all 3 seeds), stress mean 96.04, held-out 94.87, p5 87.44 -> EQUIV* (fails only the p5 >= +1 bar),
  6.9 ms/row. Useful if clean accuracy matters more than worst-case noise.
* X2-X5 XGB sweeps and the confirmation of the two X3 colsample variants changed no verdict (see conclusions_xgb.md).
* Laplacian SVM: screened only (EQUIV, lower p5); confirmation skipped (~9 CPU-hours, no expected gain).
* Deployable models refitted on A + B (combiner from inner 5-fold OOF over the A+B rows):
  models/final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib (recommended; weights 0.2 / 0.5 / 0.3, 4.0 ms/row),
  models/final_stack_lr_SVM+XGB.joblib (2.2 ms), models/final_svm_ref.joblib (1.4 ms; 0.7 ms with a float32 kernel).
  predict_row == predict on 2,000 raw rows for all three. Their expected accuracy is the study estimate above; there
  is no unseen device left to test them on.
