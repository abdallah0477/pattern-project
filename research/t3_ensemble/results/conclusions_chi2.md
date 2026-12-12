# Chi-squared kernel SVM vs the RBF reference (screening, 2026-12-11)

**Verdict: a statistical tie with the RBF-SVM, not an improvement. The RBF-SVM stays.**

## What was run
- **Kernel:** exponential chi-squared, k(x, y) = exp(−γ Σ (x_k − y_k)² / (x_k + y_k)). The kernel needs
  non-negative input, so each preprocessed feature is clipped to ±c and shifted by +c into [0, 2c].
- **Same pipeline as the reference** `svm_C3_g-8_clip2_mix0.5`: preprocessing, `mix0.5` augmentation, nested
  device-grouped CV (outer A→B / B→A, inner stratified 5-fold with augmentation inside each fold), 13 stress
  scenarios and 3 held-out noise types. Screening protocol: outer seed 0, 3 stress seeds, the same as every other
  screened member.
- **Its own tuning:** C ∈ {2¹, 2³, 2⁵, 2⁷} × γ ∈ {2⁻⁹ … 2⁻⁴} × clip ∈ {2, 3}, 48 settings. The γ range is centred
  on the chi-squared kernel's own scale (median chi² distance ≈ 117 at clip 2, ≈ 81 at clip 3).
- **Selection by inner J only** (the study's objective), never by test-device accuracy.
- Code: `chi2svm` member in `ens_core.py`, batch `chi2` in `batches.py`, `queue8.sh`; leaderboard tag `chi2screen`.
  The reference SVM was rerun in the same session (batch `chi2_ref`) because the score cache had been pruned.

## Result

| model | inner J | clean | stress mean | p5 | held-out | verdict vs RBF | McNemar (chi² right / RBF right, p) |
|---|---|---|---|---|---|---|---|
| RBF-SVM reference | **96.39** | 97.89 | **95.02** | 86.93 | 93.46 | — | — |
| chi² SVM, best inner J (clip 2, C = 2¹, γ = 2⁻⁶) | 96.35 | 97.74 | 94.91 | **87.03** | **93.53** | EQUIV | 22 / 33, p = 0.18 |
| chi² SVM, clip 2, C = 2³, γ = 2⁻⁶ (2nd by J) | 96.34 | **97.92** | 95.01 | 87.03 | 93.46 | EQUIV | 23 / 21, p = 0.88 |

- **No difference larger than the noise.** Every gap is 0.15 points or less, and McNemar finds no significant
  difference.
- **Per scenario, also within ±0.3 points.** The chi² SVM is slightly better on heavier Gaussian and Laplace noise
  and slightly worse on spikes and single-window corruption.
- **Even with hindsight it doesn't qualify.** Choosing the best of all 48 settings by test-device accuracy gives
  clean 98.03 or p5 87.03. That is still about +0.1 on p5, far short of the +1.0 the ADOPT rule needs.
- **Sensitivity to settings:**
  - **Clip 3 is consistently worse** than clip 2, the same pattern as the RBF-SVM.
  - **γ ≥ 2⁻⁵ breaks down under stress** (p5 falls to 74, and to 23 at γ = 2⁻⁴), while clean accuracy barely moves.
    Under the shift needed to make inputs non-negative, a few corrupted cells dominate the distance.
- **Not useful as an ensemble member.** It disagrees with the RBF-SVM on only about 50 of 7,209 test rows, so it adds
  almost no diversity.
- **Slower.** Like the Laplacian SVM, it needs a precomputed kernel and has no fast matrix-product path. It costs more
  per row than the RBF-SVM's ≈ 0.5 ms.

No confirmation run (3 outer seeds × 10 stress seeds): no setting is close to the ADOPT threshold, so the
confirmation stage would not change the decision.

## For the discussion
"We gave the chi-squared kernel its own grid of 48 settings, centred on its own distance scale, under the same
nested protocol. Its best setting ties the RBF-SVM (EQUIV, McNemar p = 0.18). Chi-squared is designed for histogram
data, and our per-row standardized features are signed, so it needs an artificial shift and gains nothing. We kept
the RBF kernel: it is equal on accuracy, simpler and faster."
