"""Robust HAR inference: python infer.py <data_dir>

Reads <data_dir>/1.csv .. N.csv in increasing numerical order (one sample per file), predicts each with
models/model.pkl, and writes to the current working directory:
  results.txt  one integer label 0..5 per line
  time.txt     seconds per sample (3 decimals), timed from after the CSV is loaded to after the prediction
"""
import os

# single-threaded BLAS / XGBoost: per-row work is small, and thread start-up costs more than it saves
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # model.pkl references src.preprocess and src.runtime

MODEL_PATH = ROOT / "models" / "model.pkl"
N_FEATURES = 561
FEATURE_NAMES = [str(i) for i in range(N_FEATURES)]


def _is_number(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


def load_sample(path):
    """One test CSV -> raw (561,) float vector.

    Accepts a header row or none, an optional leading index column and an optional trailing 'target' column.
    Empty cells become NaN (the preprocessor ignores NaN in its row statistics).
    """
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    rows = [ln.split(",") for ln in lines]
    header = None
    # a header is either non-numeric, or numeric column names (0,1,...,560) followed by the data row
    if rows and (len(rows) > 1 or not all(_is_number(t) or t.strip() == "" for t in rows[0])):
        header = [t.strip().strip('"') for t in rows[0]]
        rows = rows[1:]
    if len(rows) != 1:
        raise ValueError(f"{path}: expected exactly one data row, found {len(rows)}")
    vals = [float(t) if t.strip() else np.nan for t in rows[0]]
    if header is not None and len(header) == len(vals) and set(FEATURE_NAMES) <= set(header):
        pos = {h: i for i, h in enumerate(header)}
        return np.array([vals[pos[c]] for c in FEATURE_NAMES], np.float64)
    if len(vals) == N_FEATURES:
        return np.array(vals, np.float64)
    if len(vals) == N_FEATURES + 1:  # no usable header: assume a leading index column
        print(f"warning: {path} has {len(vals)} values; dropping the first as an index column", file=sys.stderr)
        return np.array(vals[1:], np.float64)
    raise ValueError(f"{path}: expected {N_FEATURES} features, found {len(vals)}")


def sorted_csvs(data_dir):
    """N.csv files sorted numerically (1, 2, ..., 10, not 1, 10, 2)."""
    files = [p for p in Path(data_dir).iterdir() if re.fullmatch(r"\d+\.csv", p.name)]
    return sorted(files, key=lambda p: int(p.stem))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python infer.py <data_dir>")
    files = sorted_csvs(sys.argv[1])
    if not files:
        sys.exit(f"no N.csv files found in {sys.argv[1]}")

    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    model.set_threads(1)
    for _ in range(20):  # warm-up: first calls pay one-off allocation / lazy-init costs
        model.predict_row(model.warmup_row)

    preds, times = [], []
    for f in files:
        x = load_sample(f)                 # disk I/O and parsing: not timed
        t0 = time.perf_counter()
        y = model.predict_row(x)           # preprocessing + inference
        times.append(time.perf_counter() - t0)
        preds.append(y)

    Path("results.txt").write_text("".join(f"{int(p)}\n" for p in preds))
    Path("time.txt").write_text("".join(f"{t:.3f}\n" for t in times))
    print(f"{len(preds)} samples -> results.txt, time.txt (mean {np.mean(times) * 1e3:.2f} ms/sample)")


if __name__ == "__main__":
    main()
