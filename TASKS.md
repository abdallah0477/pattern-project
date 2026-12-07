# Robust HAR Project — Task Breakdown

Source: `Pattern Recognition Project Fall 2026.pdf` + analysis of `data/raw/` (2026-12-07).
All decisions below are based on **our local data**, not on the original public dataset/paper.

> **T1 update:** T1 is done. Read `research/T1_decisions.md` first. Main changes since this file was written:
> - A second injected artifact exists. Columns **65–265** carry class-dependent noise on both devices: per-row std grows with the class id, and that one number alone predicts the class at ~98%. Numbers that keep this block are probably shortcut-inflated.
> - Leak-free baseline: centre cols 15–64 per row, drop cols 65–265, StandardScaler + LR → **96.95% A→B / 96.53% B→A** (`research/experiments_memo/leak.py`).
> - Never hard-code the −12.5 offset; use per-row normalization (see `research/T1_decisions.md`).
> - Data paths in our scripts now use `data/Student_Release_v2/Device_{A,B}/train_data.csv`.

---

## 0. What the data actually tells us (verified)

| Fact | Value |
|---|---|
| Files | `data/raw/Device_A-*/Device_A/train_data.csv` (3604 rows), `data/raw/Device_B-*/Device_B/train_data.csv` (3605 rows) |
| Columns | 561 numeric features (`0`..`560`) + `target` (doc says 562 — actual file has 561) |
| Classes | 6, roughly balanced (≈500–700 per class per device) |
| Missing values | none; no constant columns |
| **Device shift** | Features **15–135 (121 contiguous columns)** carry a **≈ +12.5 additive offset on Device A** vs Device B (A median ≈ 11.5, B ≈ −1.0). Scale is almost unchanged (std ratio ≈ 1.0). Shift is identical across all 6 classes (corr ≥ 0.999) → it is a calibration offset, not a label effect. |
| Heavy tails | ~80% of rows have at least one feature with robust z-score > 10 → robust scaling / clipping matters. |

Quick baselines (StandardScaler + LogisticRegression):

| Setup | Accuracy |
|---|---|
| 5-fold CV inside Device A | 93.6% |
| Train A → test B (naive) | **16.6%** (≈ chance) |
| Train B → test A (naive) | **17.3%** |
| Train A → test B, per-device standardization | 94.4% |
| Train A → test B, drop shifted block 15–135 | 94.3% |
| Train B → test A, drop shifted block 15–135 | 93.9% |

**Implications**
1. The hidden test set is very likely a **new device with its own offsets/scales, possibly on different feature blocks**. Simply dropping block 15–135 will NOT be enough — we need a method that is invariant to *unknown* per-device offsets/gains.
2. Random K-fold CV is misleading. Our main validation must be **Leave-One-Device-Out (LODO)** + **synthetic device-shift tests**.
3. Test files are **one sample per CSV**, timed per sample → per-sample (instance-level) normalization is the safe approach. Whether we may use statistics across all test files (transductive normalization) must be **confirmed with the TA** (Open question #1).
4. Accuracy dominates ranking, runtime is secondary → lightweight models (linear/SVM/GBM/small MLP) are favored; avoid heavy models unless they clearly win.

---

## Team roles (4 members — merge T4 into T3 if 3 members)

Every member owns code **and** the matching report section, and must be able to explain all phases in the discussion.

### T1 — Research & Problem Understanding (Lead: ______)  ← deep-research target
Full plan: `research/T1_plan.md`. Assumption: each test sample is processed independently (no statistics across test files).
- Verify the research claims on our own data (device classifier, hidden shifts, gain vs offset, error map).
- Close research gaps: novelty of the invariance proof, sensor gain shifts, Sitting/Standing fixes.
- Decision memo for T2/T3/T4 + stand-out checklist.
- Report: **Abstract, Introduction, Related Work, Invariance proposition**, `refs.bib`; discussion Q&A; research-track proposal (if novel).

### T2 — Data Analysis & Preprocessing / Shift Robustness (Lead: ______)
- Full EDA: per-feature A-vs-B comparison, find **feature blocks** by correlation clustering (data-driven, not from the original paper), outlier profile, class separability.
- Build `src/preprocess.py` (sklearn-compatible transformers, fit only on train):
  - Robust scaling (median/IQR), quantile clipping.
  - **Offset-invariant per-sample transforms** (e.g. within-block centering, ranks, differences between related features).
  - **Shift augmentation**: random per-block offsets, gains and noise to simulate unseen devices.
- Feature selection / dimensionality reduction: remove shift-sensitive features, mutual information, PCA/LDA — evaluated under LODO.
- Report: **Experimental Setup → preprocessing & feature selection**.

### T3 — Modeling, Validation & Tuning (Lead: ______)
- `src/validate.py`: LODO (A→B, B→A) + "synthetic device C" (B or A with random block offsets/gains) as **the** scoring protocol. Record per-sample inference time too.
- Model zoo: LogReg, Linear/RBF SVM, KNN, RandomForest, XGBoost/LightGBM, MLP, small 1D-CNN over feature vector; ensembles.
- Hyperparameter tuning (Optuna or GridSearch) on the LODO score.
- Final model training on A+B with augmentation → `models/model.pkl`.
- Report: **System Overview, Model selection, Results, Error analysis (confusion matrices; Sitting vs Standing is the expected weak spot)**.

### T4 — Inference, Packaging & Deployment (Lead: ______)
- `infer.py <data_dir>`: numeric sort of `1.csv..N.csv` (not lexicographic!), per-sample timer starting after CSV load and stopping after prediction, write `results.txt` (ints 0–5, one per line) and `time.txt` (3 decimals, one per line).
- Speed: load model once, avoid pandas overhead in the timed section, warm-up call.
- Make a fake test folder from held-out rows to test the full flow end-to-end, and a checker script for output format.
- `requirements.txt` (pinned), `readme.md`, `Dockerfile`, `code_[team].zip` packaging.
- Bonus: Hugging Face Spaces demo.
- Report: **Conclusion, limitations, deployment**; integrates the final Overleaf report + **Workload Distribution** table.

---

## Timeline (suggested)

| Week | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| 1 | Literature survey, TA questions | EDA, block discovery | LODO harness + baselines | Repo skeleton, infer.py with dummy model, test-folder generator |
| 2 | Hand-off candidate methods | Preprocessing + augmentation | Model zoo under LODO | Dockerfile, requirements, timing optimization |
| 3 | Write related work | Feature selection ablations | Tuning + ensembles, final model | End-to-end test with real model, HF deploy |
| 4 | Report review | Report sections | Results + error analysis | Final packaging, rehearsal for discussion |

## Interfaces (to avoid blocking each other)
- `src/data.py: load_device(name) -> (X: np.ndarray[n,561], y)` — T2 owns.
- `src/preprocess.py: build_preprocessor() -> sklearn Transformer` — T2 owns.
- `src/validate.py: lodo_score(pipeline) -> dict` — T3 owns. **Every experiment is reported with this function.**
- `models/model.pkl`: a single fitted sklearn `Pipeline` (preprocess + model) — T3 produces, T4 consumes.
- Experiment log: `experiments.csv` (who, date, config, A→B, B→A, synthetic-C, ms/sample).

## Open questions for the TA
1. May `infer.py` use statistics computed over **all** test CSVs (test-time / transductive normalization), or must each sample be processed independently?
2. Do test CSVs contain a header row? Same 561 columns in the same order?
3. Is the hidden test set from a new device, from A/B, or mixed?
4. What is the exact ranking formula (accuracy vs time weight)? What hardware is used for timing?
5. The doc says 562 features; the files contain 561 + target — confirm.
