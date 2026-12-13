# Robust Human Activity Recognition (HAR)

Classifies one smartphone sensor record (561 numeric features) into one of 6 activities:
0 Walking, 1 Walking upstairs, 2 Walking downstairs, 3 Sitting, 4 Standing, 5 Laying.
The system is built to survive an **unseen device**: unknown calibration offsets, sensitivity (gain) changes and noise.

**Live demo:** <https://t13pattern1220257.streamlit.app/>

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
`HAR_MODEL=<path>` makes `infer.py` load another `.pkl` exported the same way (optional).

### HTTP API

`api/app.py` serves the model over HTTP (FastAPI): single rows, batches and CSV uploads, with optional class
probabilities. Spec and run instructions: [`api/README.md`](api/README.md).

```bash
docker build -f Dockerfile.api -t har-api . && docker run --rm -p 8000:8000 har-api   # -> localhost:8000/docs
```

## The model (C_ens)

`models/model.pkl` is an equal-weight soft vote of two members on the same robust per-row preprocessing:

| member | settings | output |
|---|---|---|
| RBF-SVM | C = 8, γ = 2⁻⁸, inputs clipped to ±2 | softmax of the one-vs-rest scores |
| XGBoost | 500 rounds, depth 4, learning rate 0.2 | 6 class probabilities |

The label is the argmax of the average of the two probability vectors. There are no tuned weights.

**Preprocessing** (`src/robust_prep.py`, `RobustPreprocessor`, built on `src/preprocess.py`):
1. NaN, infinite and absurd values (|x| ≥ 1000) become missing. Columns 65–265 are dropped: they carry injected,
   class-dependent noise, which is a label shortcut. 360 columns remain.
2. **Outlier flag.** Per row, a cell whose robust window score ((value − window median) / MAD) falls outside the
   training range (0.05–99.95% quantiles, widened by 25%) is set to missing. Clean rows are untouched.
3. **Per-row window standardization.** The kept columns are split into 19 windows of 20 related features. Within
   each window, subtract the row's median and divide by the row's std (with a small floor). This cancels any offset
   and any positive gain applied to a whole window exactly, so no device offset is hard-coded. Then a
   StandardScaler fitted on training data.
4. **KNN imputation.** Missing cells are filled with the mean of the 10 most similar training rows (bank of 4,000),
   measured on the cells that are present; values are clipped to ±10. Clean rows take a fast path.

**Training** (`tools/export_robust.py`): all 7,209 labelled rows (devices A + B) plus synthetic copies: three copies
with random gain, offset and noise on random feature groups, and one **physical calibration** copy (per-column
offsets, per-sensor gain ×0.5–×2 applied the way gain affects each feature type, accelerometer axis bias, mild
noise). Only training rows are augmented.

**Fast trees.** The 3,000 XGBoost trees are stored as padded NumPy arrays (each tree completed to depth 4 in heap
order), so all trees are walked together with four vectorized look-ups. Labels are identical to the xgboost library
on 7,209 clean and 54,090 corrupted rows, at a quarter of the time, and inference does not import xgboost.

### Expected performance

No device is left unseen, so the numbers come from the leave-one-device-out study `research/t4_robust/`
(train on one device, test on the other, 3 seeds; pre-registration `PREREG.md`). Each corruption family is scored
by a model that never trained on it:

| clean | calibration | geometry (axis swaps) | noise | missing | impulse | sealed drift/spectral |
|---|---|---|---|---|---|---|
| 98.16% | 88.7 | 52.3 | 92.1 | 86.7 | 95.3 | 95.2 |

Inference: about 2.7 ms per clean sample and about 12 ms for a sample with missing or flagged cells (KNN search),
on one CPU thread; `infer.py` averaged 3.8 ms over 300 test files. The known weak spot is swapped or flipped axes.

### Rebuilding `models/model.pkl`

`model.pkl` (43 MB) is shipped in the submission zip but is not tracked in git. In a fresh clone:

```bash
pip install -r requirements-dev.txt
python tools/export_robust.py      # fit on A+B, verify against the research code, write models/model.pkl
```

The export checks that the runtime preprocessor and predictions equal the research code on clean and corrupted rows,
for both the single-row and batch paths.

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
| `infer.py` | inference entry point (batch of CSV files) |
| `api/` | HTTP inference API (FastAPI) and its spec |
| `Dockerfile`, `Dockerfile.api` | images: batch inference, HTTP API |
| `src/` | data loading, preprocessing, stress scenarios, inference runtime |
| `models/` | `model.pkl` (C_ens) and its `README.md` |
| `research/` | T1–T4 studies: decisions, scripts, results, figures; `t4_robust/` holds the study behind the model |
| `eda/` | exploratory notebooks |
| `tests/`, `tests.md` | unit tests and the experiment log |
| `tools/` | model export, fake test folder, output checker, notebook builders |
| `report/` | report sources |
