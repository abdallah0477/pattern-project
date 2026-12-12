# Drop vs rebuild vs keep columns 65-265 (PREREG addenda 4 and 5, run 2026-12-12)

Protocol: T4 confirmation (aug seeds 0-2, fresh corruption seeds, both directions, LOFO, F6 once), equal-weight SVM + XGB
ensemble, same recipe as the deployed C_ens. Table: `rf_keep_table.md`; script `../rf_analyse.py`; log `logs/rf_keep.log`.
Code check: a re-run of C_ens after the code change reproduces the stored C_ens predictions exactly.

- **RF1 (ridge rebuild from the clean columns): not adopted.** Clean 98.02 vs 98.16 (lower on all 3 seeds; McNemar
  p = 0.034 / 0.35 / 0.12 in favour of dropping), LOFO mean -0.45, F6 -0.30, more sit/stand errors. The +0.1 to +0.6 seen
  in T2 (early pipeline, one seed) does not survive window standardization + augmentation + the ensemble.
- **K1 (keep the raw block, as another team does): better on our data, by relying on the shortcut.**
  - Same-pattern test device: clean 98.59 vs 98.16 (+0.43; McNemar p = 0.007 / 0.0008 / 0.018), sit recall +1.5,
    LOFO mean +5.5 (geometry +9.3), p5 29.7 vs 14.3, F6 +2.3.
  - Shortcut broken: L1 (wrong class's noise level) 80.4 (-18.2); L2 (all rows at the class-5 level) 69.6 (-29.0).
    The deployed model is unaffected (98.16) because it never reads the block.
  - If the corruption also hits the block: noise 82.8 (vs 92.1 for C_ens), missing 85.3 (vs 86.7), impulse 91.6
    (vs 86.1); LOFO mean 82.8 vs 81.2.
- **Reading:** dropping costs about 0.4 points of clean accuracy if, and only if, the hidden device carries the same
  class-dependent noise; keeping costs 18-29 points if it does not. Break-even: keeping pays off on clean accuracy only
  if P(pattern persists) > about 0.98 (0.43·p = 18.2·(1-p) for L1; 29.0 for L2 gives 0.985).
  The rebuilt (non-leaky) part of the block adds nothing, so K1's gain comes from reading the noise level, not from
  extra real signal we can recover. The genuine time-domain gyroscope / jerk / magnitude signal in the block is not
  separable from the injected noise (T2: SNR ≈ 0.009).
