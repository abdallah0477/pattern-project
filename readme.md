# Robust Human Activity Recognition (HAR)

Classifies one smartphone sensor record (561 numeric features) into one of 6 activities:
0 Walking, 1 Walking upstairs, 2 Walking downstairs, 3 Sitting, 4 Standing, 5 Laying.
The system is built to survive an **unseen device**: unknown calibration offsets, sensitivity (gain) changes and noise.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python infer.py path/to/data          # data/1.csv .. data/N.csv
```

`infer.py` writes two files to the **current working directory**:

| file | content |
|---|---|
| `results.txt` | one predicted label (integer 0–5) per line, line *i* = `i.csv` |
| `time.txt` | seconds per sample, 3 decimals, one per line |

Files are processed in numerical order (1, 2, …, 10, 11, not 1, 10, 11, 2). The timer starts after the CSV is read
and stops after the prediction, so it covers preprocessing + inference only. The model is loaded once and warmed up
before the first timed sample.

Accepted CSV layouts: a single row of 561 values, with or without a header row (`0,1,…,560`). A header that also
names a `target` or index column is handled by column name. Empty, NaN or infinite cells are tolerated.

### Docker

```bash
docker build -t har .
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data:ro" -v "$PWD/out:/out" har /data
# -> out/results.txt, out/time.txt
```

`--user` makes the output files belong to you instead of root (Linux/WSL; leave it out on Windows PowerShell).
Create `out/` first, so Docker doesn't create it as root.

The image contains only `infer.py`, `src/` and `models/model.pkl`, on `python:3.12-slim` with the pinned
`requirements.txt` (using `xgboost-cpu`, the same library without the CUDA dependency).

## The model

`models/model.pkl` is a soft-voting ensemble of three members. Each member has its own preprocessing:

| member | input | output |
|---|---|---|
| RBF-SVM (C = 8, γ = 2⁻⁸), inputs clipped to ±2 | per-row normalized features | 15 one-vs-one decisions → Platt-calibrated probabilities |
| XGBoost (500 rounds, depth 4) | same | 6 class probabilities |
| RBF-SVM, same settings, trained with stronger noise | same | Platt-calibrated probabilities |

The prediction is the argmax of the weighted average of the three probability vectors (weights 0.2 / 0.5 / 0.3).
The weights were chosen on inner out-of-fold predictions to maximise the robust objective J.

**Preprocessing** (`src/preprocess.py`, `HARPreprocessor`):
1. Drop columns 65–265. They carry injected, class-dependent noise, which is a label shortcut. 360 columns remain.
2. Per-row window standardization: the kept columns are split into 19 windows of related features. Within each
   window, subtract the row's median and divide by the row's std (with a small floor). This cancels any offset and
   any positive gain applied to a whole window exactly, so no device offset is hard-coded.
3. StandardScaler fitted on training data, then clip to ±10.

**Training** (`research/t3_ensemble/final_fit.py`):
- The members are trained on all 7,209 labelled rows (devices A + B) plus synthetic copies. In each copy, random
  feature groups get a random gain, offset and noise, to imitate unseen devices. Only training rows are augmented.
- The combiner (Platt calibrators and vote weights) is fitted on inner 5-fold out-of-fold predictions over the
  original rows. Augmentation is done inside each training fold only.

**Expected performance.** No device is left unseen, so the numbers come from the leave-one-device-out study
(train on one device, test on the other, 3 seeds × 10 stress seeds; `research/t3_ensemble/results/SUMMARY.md`):

| | clean | stress mean | stress worst case (p5) | held-out noise types |
|---|---|---|---|---|
| this ensemble | 97.98% | 95.55% | 87.94% | 94.28% |
| single SVM (baseline) | 97.91% | 95.03% | 86.80% | 93.52% |

Inference takes about 4.3 ms per sample on one CPU thread.

### Rebuilding `models/model.pkl`

`model.pkl` (74 MB) is shipped in the submission zip but is not tracked in git. In a fresh clone, rebuild it:

```bash
pip install -r requirements-dev.txt
OMP_NUM_THREADS=3 python research/t3_ensemble/final_fit.py --xgb xgb_d4_n500   # refit (writes models/final_*.joblib)
python tools/export_model.py                                                  # export + verify -> models/model.pkl
```

`export_model.py` copies the fitted numbers into the lean runtime `src/runtime.py`, so `infer.py` doesn't need the
research code. It checks that the exported model gives the same label as the original on all 7,209 A+B rows and on
2,000 stressed rows (including NaN cells), for both the single-row and batch paths.

### Testing the pipeline end to end

```bash
python tools/make_test_folder.py --out /tmp/har_test --n 300 [--header] [--stress "S3 gain+offset"]
cd /tmp && python /path/to/infer.py /tmp/har_test
python /path/to/tools/check_outputs.py /tmp/har_test /tmp/har_test_labels.txt   # format check + accuracy
```

The fake rows come from the training devices, so accuracy here only checks the plumbing.

## Repository layout

| path | content |
|---|---|
| `infer.py` | inference entry point |
| `src/` | data loading, preprocessing, stress scenarios, inference runtime |
| `models/` | `model.pkl` (deployed), JSON records of the final and per-fold models, `README.md` |
| `research/` | T1–T3 studies: decisions, scripts, results, figures; `t3_ensemble/` holds the final model study |
| `eda/` | exploratory notebooks |
| `tests/`, `tests.md` | unit tests and the experiment log |
| `tools/` | model export, fake test folder, output checker, notebook builders |
| `report/` | report sections and bibliography |
