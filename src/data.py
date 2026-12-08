"""Data loading for the robust HAR project.

Training data: data/Student_Release_v2/Device_{A,B}/train_data.csv
(columns '0'..'560' = features, 'target' = label 0-5).
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_FEATURES = 561
FEATURE_COLS = [str(i) for i in range(N_FEATURES)]
CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "Student_Release_v2"


def load_device(name, data_dir=None):
    """Load one training device ('A' or 'B').

    Returns X (n, 561) float64 and y (n,) int64, rows in file order.
    """
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    df = pd.read_csv(data_dir / f"Device_{name}" / "train_data.csv")
    X = df[FEATURE_COLS].to_numpy(np.float64)
    y = df["target"].to_numpy(np.int64)
    return X, y


def read_sample(path):
    """Read one test CSV into a (561,) float64 vector.

    The test-file format is not confirmed, so this accepts: a header row or none,
    an optional 'target' column, and either one row of 561 values or one value per line.
    """
    raw = pd.read_csv(path, header=None, dtype=str)
    first = [str(v).strip() for v in raw.iloc[0].tolist()]
    # a header is either non-numeric, or the column names "0", "1", ..., "560" (numeric-looking)
    has_header = (any(not _is_number(v) for v in first)
                  or (len(first) >= N_FEATURES and first[:N_FEATURES] == FEATURE_COLS))
    if has_header:
        raw.columns = [str(c).strip() for c in first]
        raw = raw.iloc[1:]
        raw = raw.drop(columns=[c for c in raw.columns if c.lower() in ("target", "label")], errors="ignore")
    vals = raw.to_numpy(dtype=np.float64).ravel()
    if vals.size != N_FEATURES:
        raise ValueError(f"{path}: expected {N_FEATURES} values, got {vals.size}")
    return vals


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False
