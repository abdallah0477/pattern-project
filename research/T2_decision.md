# T2 decisions: preprocessing, feature selection, robustness

Status: **T2 finished** (2026-12-08). This file gives the final choices and the evidence for each. Every experiment behind them is listed in [`../tests.md`](../tests.md).
Validation everywhere: leave-one-device-out (train A, test B and the reverse) plus synthetic unseen-device stress tests. Random K-fold was never used for decisions.

---

## 1. Final pipeline

Code: `src/preprocess.py`, `src/data.py`, `src/stress.py`. Checks: `tests/test_preprocess.py` (6 tests, all pass).

| Step | What | Where it applies |
|---|---|---|
| 1 | **Drop columns 65–265** (201 columns of injected class-dependent noise) | train + test |
| 2 | **Per-row median/std standardization inside contiguous windows of 20 kept columns.** Windows never cross the 15–64 offset-block boundary, and there is a std floor of 0.1 × the median training row-std | train + test (uses only the row itself) |
| 3 | **StandardScaler** fitted on training data, then **clip to ±10** | train + test |
| 4 | **NaN/inf guard**: bad cells are ignored by the window statistics and then set to the training mean | test (and train) |
| 5 | **Augmentation**: 2 extra copies per training row. Each row gets random gains (0.67–1.5) and offsets (±2 std) on 1–3 random column groups, plus **Gaussian noise 0.05 × column std** (per-row level × U(0.5, 1.5)) | **training only** |
| 6 | **All 360 kept features**; no feature selection, no projection | — |

```python
from src.data import load_device
from src.preprocess import HARPreprocessor, augment
X, y = load_device("A")
Xa, ya = augment(X, y, noise_std=0.05)        # use noise_std=0.05 for HGB; 0.0 for LR (see 2.6)
prep = HARPreprocessor().fit(Xa)              # defaults = final choices
model.fit(prep.transform(Xa), ya)
pred = model.predict(prep.transform_row(x)[None])   # one test sample
```

Default parameters (`HARPreprocessor()`): `noisy=(65, 265)`, `offset_block=(15, 64)`, `win=20`, `floor_frac=0.1`, `clip=10`, `scale="std"`, `win_clip=None`, `raw_clip=None`.

**Assumption:** each test CSV is processed on its own; no statistics are pooled across test files.

---

## 2. Decisions and evidence

### 2.1 Drop columns 65–265 (do not denoise, do not use)
- **Finding:** columns 65–265 carry zero-mean Gaussian noise, independent per cell, with an absolute std that rises linearly with the class id. The noise std per class is 0.149, 1.102, 2.059, 3.011, 4.006, 4.986 (Device A, measured from the duplicate columns 200–212 and 213–225). Both devices show the same pattern. The signal-to-noise ratio is about 0.009.
- **Why it matters:** the noise level alone predicts the class at **98.03%** (train A, test B). It is a label shortcut and will not hold on the hidden device.
- **The boundaries are exact:** the class-5 minus class-0 variance excess is 0.02 at column 64, **24.0** at column 65, **22.24** at column 265, and −0.03 at column 266.
- **The rule is stable:** Nogueira Φ = 1.000. A alone, B alone and 100 bootstraps all flag exactly the same 201 columns.
- **Rejected alternatives:**

  | Option | Result |
  |---|---|
  | Keep the columns (RBF-SVM) | 98.78/98.92 when clean, but **56%** when the noise is equalised: the leak |
  | Divide each row by its own noise level | 94.98/94.31 clean, and still leaks |
  | Rebuild from clean columns (ridge) | +0.1 to +0.6 over dropping; not significance-tested and not worth the complexity |

### 2.2 Per-row window standardization (not a hard-coded −12.5)
- **Finding:** columns 15–135 carry a pure additive offset on Device A. The mean difference is −12.4968 with sd 0.053 across columns, the gain is about 1 (median 0.997), and the shift is identical for every class.
- **Why per-row:** subtracting the row median and dividing by the row std inside a window cancels any offset or positive gain shared by that window. This is the known LayerNorm property; the invariance test passes to within 1e-9. The approach also works on a new device whose offsets sit elsewhere.
- **Evidence:**
  - Naive cross-device accuracy is **16.56% / 17.29%** (chance level).
  - Per-row centering removes the device signal completely: the device-classifier AUC drops from **1.0 to 0.49**.
  - Final P3e: HGB **97.84 / 98.09**, LR **97.25 / 96.84**.

### 2.3 Window width 20
| Width | HGB clean avg | HGB stress mean | HGB stress worst | McNemar vs 20 (HGB) |
|---|---|---|---|---|
| 10 | 97.71 | 97.06 | 61.88 | p = 0.111 |
| **20** | **97.96** | **97.23** | **68.73** | — |
| 30 | 98.03 | 96.97 | 49.28 | p = 0.702 |
| 40 | 98.06 | 96.73 | **18.78** | p = 0.562 |

- Clean accuracy is statistically equal across widths for HGB.
- Width 20 has the best robustness. Wider windows collapse in the worst case.
- For LR, widths 30 and 40 are significantly worse (p = 0.013 and p = 0.001).

### 2.4 Spread estimator: std (not MAD / IQR)
| Spread | HGB clean | McNemar vs std | HGB stress mean / p5 |
|---|---|---|---|
| **std** | **97.96** | — | **93.12 / 72.30** |
| MAD | 97.39 | p < 0.001 (worse) | 91.69 / 64.60 |
| IQR | 97.54 | p = 0.009 (worse) | 92.97 / 71.55 |
| max(std, MAD) | 98.04 | p = 0.53 (same) | 93.19 / 72.44 |

MAD and IQR help only against spikes and hurt everything else. max(std, MAD) brings no gain.

### 2.5 No removal of training outliers
| Isolation Forest removal | HGB clean | McNemar vs none | Stress mean / p5 |
|---|---|---|---|
| none | **97.96** | — | **93.12 / 72.30** |
| 1% | 97.86 | p = 0.52 | 92.86 / 70.76 |
| 5% | 97.68 | p = 0.06 | 92.53 / 71.17 |

Removal never helps, and the research agrees: unusual rows are exactly the device variety the model needs.

### 2.6 Noise augmentation 0.05 (for HGB)
| Training noise | HGB clean | McNemar vs none | Stress mean | Stress p5 | Verdict |
|---|---|---|---|---|---|
| 0 | 97.96 | — | 93.12 | 72.30 | — |
| **0.05** | **97.92** | **p = 0.84 (same)** | **93.61** | **75.51 (+3.2)** | **adopt** |
| 0.2 | 97.59 | p = 0.016 (worse) | 93.89 | 80.21 | reject |
| 0.5 | 97.41 | p = 0.001 (worse) | 94.31 | 84.52 | reject |

- **0.05 is the only level that adds robustness at no cost.** Larger noise hurts Sitting recall (95.6 → 93.9).
- **For LR nothing passes the rule** (noise 0.05: p = 0.076, p5 only +0.6), so LR keeps `noise_std = 0`.

### 2.7 No clipping before or inside the windows
| Option | HGB clean | Comment |
|---|---|---|
| Clip inside windows (median ± k·MAD), k = 3 / 5 | 97.70 / 97.59 | Spikes at 5%: HGB 88.8 → 93.8, LR 67.4 → 83.7; but noise robustness and clean accuracy drop (k = 5: p = 0.008) |
| **Naive raw clip to the training range** | **78.82** (B→A 64.54) | Clips the legitimately offset block of the other device; **never clip before per-row normalization** |

### 2.8 No feature selection and no projection (all 360 features)
- **Selection inside each fold** (ANOVA-F, MI, L1-logistic, mRMR, 3 random orders; k = 30–200):
  - No method beats all 360 features.
  - ANOVA-F and MI are often **worse than random** at the same k, because they pick redundant near-duplicates.
  - The best is **L1-logistic with k = 150**, which equals 360 for HGB (97.96, p = 1.0). It is not adopted because it does not make HGB faster (see 2.9).
- **Projections:**
  - PCA alone is worse for both models (HGB with 10–100 components: 92.2–95.6).
  - PCA appended to the 360 features is neutral (p ≥ 0.24).
  - LDA alone or appended is worse.
- **Leakage check (E0):** training on shuffled labels gives 18–20%, which is chance (the largest class is about 19.5%).

### 2.9 Latency (one test row, µs, A→B models)
| Stage | Median |
|---|---|
| `read_sample` (disk; outside the timer) | 19,625 |
| `transform_row` | 375 |
| LR, numpy `argmax(z @ W + b)` | 3 |
| LR, sklearn `predict` | 36 |
| HGB, sklearn `predict` (default threads) | 6,871 |
| HGB, sklearn `predict` (**1 thread**) | **5,310** |

HGB cost comes from 196 trees × 6 classes plus sklearn overhead, not from the number of features. `assume_finite` makes no difference.

---

## 3. Hand-off

**To T3 (models):**
- Use `HARPreprocessor()` with `augment(noise_std=0.05)`. Evaluate with `src/stress.py` (S2–S7), both directions.
- Apply the decision rule fixed in advance:
  - clean accuracy within 0.3 points or McNemar p ≥ 0.05;
  - stress mean not lower;
  - stress p5 up by at least 1 point.
- Open items:
  - tune HGB (trees, depth, learning rate);
  - try LightGBM (not installed), an SVM with augmentation, and an MLP;
  - a dedicated Sitting/Standing fix (sit/stand is still the weakest pair: HGB recall about 95.6 / 96.3);
  - McNemar or critical-difference comparison of the final candidates;
  - train the final model on A + B.
- E9 shows the two fold models lean on different windows (cols 551–560: drop 22.4 for the A→B model vs 0.25 for B→A). Worth checking that the final A + B model is not dominated by one window.

**To T4 (inference):**
- Use `read_sample()` + `transform_row()`.
- Run HGB with 1 thread (`threadpoolctl`) for about 23% speed-up.
- Consider treelite/ONNX for HGB.
- `read_sample` (pandas, about 20 ms) is outside the timer but dominates total runtime; a lighter CSV reader would help the wall-clock time.

**Not done / limits:**
- Robustness to shifts **unlike** our stress families is unknown.
- The stress tests were designed by us.
- Whether the hidden test set keeps the injected noise pattern is unknown (decision: do not rely on it).
- The writer's "augmentation-sensitivity screen" (E7) was not run.
